use super::*;

/// `tests/goldens/gguf_dequant.bin`, written by
/// `tools/reference/glm53/gguf_dequant_golden.c`: records of (type id, block
/// count, raw blocks, decoded f32 values), the blocks from ds4's quantizer
/// and from random bytes, the values from ds4's reference formulas.
const GOLDEN: &[u8] = include_bytes!("../goldens/gguf_dequant.bin");

/// `tests/goldens/gguf_dequant_gemma4.bin`, written by
/// `tools/reference/gemma4/gguf_dequant_golden.c`: the same records for
/// the types Gemma 4's files add, blocks from those files, values from
/// ggml's own dequantization (llama.cpp 0.6.0).
const GOLDEN_GEMMA4: &[u8] = include_bytes!("../goldens/gguf_dequant_gemma4.bin");

struct Record<'a> {
    ty: GgmlType,
    raw: &'a [u8],
    values: Vec<f32>,
}

fn records() -> Vec<Record<'static>> {
    records_of(GOLDEN)
}

fn records_of(golden: &'static [u8]) -> Vec<Record<'static>> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < golden.len() {
        let id = u32::from_le_bytes(golden[at..at + 4].try_into().unwrap());
        let n = u32::from_le_bytes(golden[at + 4..at + 8].try_into().unwrap()) as usize;
        at += 8;
        let ty = GgmlType::from_id(id).expect("golden type");
        let raw = &golden[at..at + n * ty.block_bytes()];
        at += raw.len();
        let count = n * ty.block_values();
        let values = golden[at..at + 4 * count]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        at += 4 * count;
        out.push(Record { ty, raw, values });
    }
    out
}

#[test]
fn dequantize_matches_ds4_bit_for_bit() {
    let records = records();
    let mut seen = std::collections::BTreeSet::new();
    for r in &records {
        let mut out = vec![0f32; r.values.len()];
        dequantize(r.ty, r.raw, &mut out).unwrap();
        for (i, (a, b)) in out.iter().zip(&r.values).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{:?} value {i}: lily {a} ds4 {b}",
                r.ty
            );
        }
        seen.insert(r.ty.name());
    }
    assert_eq!(
        seen.into_iter().collect::<Vec<_>>(),
        ["IQ2_XXS", "Q2_K", "Q4_K", "Q8_0"],
        "every quantized type is covered"
    );
}

#[test]
fn dequantize_matches_ggml_bit_for_bit() {
    let mut seen = std::collections::BTreeSet::new();
    for r in records_of(GOLDEN_GEMMA4) {
        let mut out = vec![0f32; r.values.len()];
        dequantize(r.ty, r.raw, &mut out).unwrap();
        for (i, (a, b)) in out.iter().zip(&r.values).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{:?} value {i}: lily {a} ggml {b}",
                r.ty
            );
        }
        seen.insert(r.ty.name());
    }
    assert_eq!(
        seen.into_iter().collect::<Vec<_>>(),
        ["IQ2_S", "IQ4_NL", "Q4_0", "Q5_K", "Q6_K"],
        "every Gemma 4 type is covered"
    );
}

#[test]
fn ksigns_matches_ggml_table() {
    // The first and last rows of ggml's literal table.
    assert_eq!(
        KSIGNS_IQ2XS[..16],
        [0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15]
    );
    assert_eq!(
        KSIGNS_IQ2XS[112..],
        [
            240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126,
            255
        ]
    );
}

#[test]
fn row_bytes_of_each_type() {
    assert_eq!(GgmlType::Q8_0.row_bytes(4096).unwrap(), 4352);
    assert_eq!(GgmlType::Q4K.row_bytes(4096).unwrap(), 2304);
    assert_eq!(GgmlType::Q2K.row_bytes(2048).unwrap(), 672);
    assert_eq!(GgmlType::Iq2Xxs.row_bytes(4096).unwrap(), 1056);
    assert_eq!(GgmlType::Bf16.row_bytes(4096).unwrap(), 8192);
    assert!(GgmlType::Q4K.row_bytes(128).is_err());
}

/// Writes a small GGUF with every metadata kind and two tensors and reads
/// it back.
#[test]
fn open_reads_header_and_tensor_table() {
    fn s(out: &mut Vec<u8>, v: &str) {
        out.extend((v.len() as u64).to_le_bytes());
        out.extend(v.as_bytes());
    }
    let mut f = Vec::new();
    f.extend(b"GGUF");
    f.extend(3u32.to_le_bytes());
    f.extend(2u64.to_le_bytes()); // tensors
    f.extend(4u64.to_le_bytes()); // metadata
    s(&mut f, "general.architecture");
    f.extend(8u32.to_le_bytes());
    s(&mut f, "glm5-next");
    s(&mut f, "glm5-next.block_count");
    f.extend(4u32.to_le_bytes());
    f.extend(46u32.to_le_bytes());
    s(&mut f, "glm5-next.eps");
    f.extend(6u32.to_le_bytes());
    f.extend(1e-5f32.to_le_bytes());
    s(&mut f, "glm5-next.layer_types");
    f.extend(9u32.to_le_bytes());
    f.extend(5u32.to_le_bytes()); // i32 elements
    f.extend(3u64.to_le_bytes());
    for v in [0i32, 0, 1] {
        f.extend(v.to_le_bytes());
    }
    s(&mut f, "a.weight");
    f.extend(2u32.to_le_bytes());
    f.extend(32u64.to_le_bytes());
    f.extend(2u64.to_le_bytes());
    f.extend(8u32.to_le_bytes()); // Q8_0
    f.extend(0u64.to_le_bytes());
    s(&mut f, "b.weight");
    f.extend(1u32.to_le_bytes());
    f.extend(3u64.to_le_bytes());
    f.extend(0u32.to_le_bytes()); // F32
    f.extend(96u64.to_le_bytes());
    while !f.len().is_multiple_of(32) {
        f.push(0);
    }
    let data = f.len() as u64;
    // Two Q8_0 rows: scale 0.5, values 0..32 and -(0..32).
    for sign in [1i8, -1] {
        f.extend(half::f16::from_f32(0.5).to_bits().to_le_bytes());
        f.extend((0..32).map(|i| (sign * i as i8) as u8));
    }
    f.resize(data as usize + 96, 0);
    for v in [1.5f32, -2.0, 3.25] {
        f.extend(v.to_le_bytes());
    }
    let dir =
        std::env::temp_dir().join(format!("lily-gguf-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t.gguf");
    std::fs::write(&path, &f).unwrap();

    let g = Gguf::open(&path).unwrap();
    assert_eq!(g.architecture().unwrap(), "glm5-next");
    assert_eq!(g.u64("glm5-next.block_count").unwrap(), 46);
    assert_eq!(g.f32("glm5-next.eps").unwrap(), 1e-5);
    let Some(Value::Array(types)) = g.get("glm5-next.layer_types") else { panic!() };
    assert_eq!(
        types.iter().map(|v| v.as_u64().unwrap()).collect::<Vec<_>>(),
        [0, 0, 1]
    );
    let a = g.require("a.weight").unwrap();
    assert_eq!(
        (a.ty, a.offset, a.bytes, a.rows(), a.row_len()),
        (GgmlType::Q8_0, data, 68, 2, 32)
    );
    let rows = g.read_rows_f32(a, 1..2).unwrap();
    assert_eq!(rows, (0..32).map(|i| -0.5 * i as f32).collect::<Vec<_>>());
    let b = g.require("b.weight").unwrap();
    assert_eq!(g.read_rows_f32(b, 0..1).unwrap(), [1.5, -2.0, 3.25]);
    assert!(g.tensor("c.weight").is_none());
    std::fs::remove_dir_all(&dir).ok();
}

/// An I32 table (DeepSeek V4's hash routing) reads back as integers, and
/// as exact f32 through the generic decoder; other types are refused.
#[test]
fn i32_tables_read_back() {
    let mut f = Vec::new();
    f.extend(b"GGUF");
    f.extend(3u32.to_le_bytes());
    f.extend(1u64.to_le_bytes()); // tensors
    f.extend(0u64.to_le_bytes()); // metadata
    f.extend(7u64.to_le_bytes());
    f.extend(b"t.table");
    f.extend(2u32.to_le_bytes());
    f.extend(3u64.to_le_bytes());
    f.extend(2u64.to_le_bytes());
    f.extend(26u32.to_le_bytes()); // I32
    f.extend(0u64.to_le_bytes());
    while !f.len().is_multiple_of(32) {
        f.push(0);
    }
    let vals = [5i32, 255, 0, -1, 17, 128];
    for v in vals {
        f.extend(v.to_le_bytes());
    }
    let dir =
        std::env::temp_dir().join(format!("lily-gguf-i32-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t.gguf");
    std::fs::write(&path, &f).unwrap();
    let g = Gguf::open(&path).unwrap();
    let t = g.require("t.table").unwrap();
    assert_eq!((t.ty, t.row_len(), t.rows(), t.bytes), (GgmlType::I32, 3, 2, 24));
    assert_eq!(g.read_rows_i32(t, 1..2).unwrap(), [-1, 17, 128]);
    assert_eq!(g.read_rows_f32(t, 0..2).unwrap(), vals.map(|v| v as f32));
    assert!(g.read_rows_i32(t, 1..3).is_err());
    std::fs::remove_dir_all(&dir).ok();
}

/// Bytes of a GGUF v3 file: header counts, then `body` (metadata and the
/// tensor table), padded with zeros to `len`.
fn gguf_bytes(n_tensors: u64, n_kv: u64, body: &[u8], len: usize) -> Vec<u8> {
    let mut f = Vec::from(&b"GGUF"[..]);
    f.extend(3u32.to_le_bytes());
    f.extend(n_tensors.to_le_bytes());
    f.extend(n_kv.to_le_bytes());
    f.extend(body);
    if f.len() < len {
        f.resize(len, 0);
    }
    f
}

/// One tensor entry: name `t`, the dimensions, type F32, `offset`.
fn tensor_entry(dims: &[u64], offset: u64) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(1u64.to_le_bytes());
    b.push(b't');
    b.extend((dims.len() as u32).to_le_bytes());
    for d in dims {
        b.extend(d.to_le_bytes());
    }
    b.extend(0u32.to_le_bytes());
    b.extend(offset.to_le_bytes());
    b
}

/// Opens `bytes` as a file and returns the error (the open must fail, and
/// must not panic or abort, in debug and release builds alike).
fn open_err(name: &str, bytes: &[u8]) -> String {
    let dir =
        std::env::temp_dir().join(format!("lily-gguf-bad-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.gguf"));
    std::fs::write(&path, bytes).unwrap();
    let r = std::panic::catch_unwind(|| Gguf::open(&path));
    std::fs::remove_file(&path).ok();
    match r {
        Ok(Ok(_)) => panic!("{name}: a malformed file was accepted"),
        Ok(Err(e)) => format!("{e:#}"),
        Err(_) => panic!("{name}: the reader panicked"),
    }
}

/// llama.cpp writes all four dimensions of every tensor since its #31845;
/// they read as the shorter form that files had before. Only trailing ones
/// go, and one dimension always stays.
#[test]
fn trailing_dimensions_of_one_are_dropped() {
    let cases: [(&str, &[u64], &[u64]); 5] = [
        ("vector", &[3, 1, 1, 1], &[3]),
        ("matrix", &[4, 2, 1, 1], &[4, 2]),
        ("scalar", &[1, 1, 1, 1], &[1]),
        ("inner-one", &[3, 1, 2, 1], &[3, 1, 2]),
        ("short", &[5, 3], &[5, 3]),
    ];
    let dir =
        std::env::temp_dir().join(format!("lily-gguf-dims-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, written, read) in cases {
        let path = dir.join(format!("{name}.gguf"));
        std::fs::write(&path, gguf_bytes(1, 0, &tensor_entry(written, 0), 256))
            .unwrap();
        let g = Gguf::open(&path).unwrap();
        let t = g.require("t").unwrap();
        assert_eq!(t.dims, read, "{name}");
        assert_eq!(t.bytes, 4 * written.iter().product::<u64>(), "{name}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn malformed_tensor_tables_are_errors() {
    // The review's cases (128-byte files, one F32 tensor, data at 64).
    let cases: [(&str, Vec<u64>, u64, &str); 8] = [
        ("offset-wrap", vec![1], u64::MAX - 63, "overflow"),
        ("row-size-wrap", vec![1u64 << 62], 0, "overflow"),
        ("rows-wrap", vec![1, 1u64 << 63, 2], 0, "overflow"),
        ("unaligned", vec![1], 1, "multiple"),
        ("zero-dim", vec![0], 0, "zero dimension"),
        // As llama.cpp writes an empty tensor since its #31845.
        ("zero-of-four", vec![64, 0, 1, 1], 0, "zero dimension"),
        ("no-dims", vec![], 0, "0 dimensions"),
        ("five-dims", vec![1; 5], 0, "5 dimensions"),
    ];
    for (name, dims, offset, want) in cases {
        let e = open_err(name, &gguf_bytes(1, 0, &tensor_entry(&dims, offset), 128));
        assert!(e.contains(want), "{name}: {e}");
    }
    // A tensor past the end, and a duplicate name.
    let e = open_err("past-end", &gguf_bytes(1, 0, &tensor_entry(&[64], 0), 128));
    assert!(e.contains("past the file"), "{e}");
    let mut two = tensor_entry(&[1], 0);
    two.extend(tensor_entry(&[1], 32));
    let e = open_err("duplicate", &gguf_bytes(2, 0, &two, 256));
    assert!(e.contains("appears twice"), "{e}");
}

#[test]
fn malformed_metadata_is_an_error() {
    fn kv(key: &str, ty: u32, value: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend((key.len() as u64).to_le_bytes());
        b.extend(key.as_bytes());
        b.extend(ty.to_le_bytes());
        b.extend(value);
        b
    }
    // Truncated: a header that stops inside its counts, and one inside a key.
    let full = gguf_bytes(
        0,
        1,
        &kv("general.name", 8, &[3, 0, 0, 0, 0, 0, 0, 0, b'a', b'b', b'c']),
        0,
    );
    for cut in [10, 20, 30, full.len() - 1] {
        let e = open_err(&format!("truncated-{cut}"), &full[..cut]);
        assert!(
            e.contains("ends early")
                || e.contains("past the end")
                || e.contains("does not fit"),
            "{e}"
        );
    }
    // Impossible counts.
    let e = open_err("huge-tensor-count", &gguf_bytes(u64::MAX, 0, &[], 64));
    assert!(e.contains("count"), "{e}");
    let e = open_err("huge-kv-count", &gguf_bytes(0, u64::MAX / 2, &[], 64));
    assert!(e.contains("count"), "{e}");
    // A string longer than the file, an array longer than the file.
    let e = open_err(
        "huge-string",
        &gguf_bytes(0, 1, &kv("k", 8, &u64::MAX.to_le_bytes()), 64),
    );
    assert!(e.contains("past the end"), "{e}");
    let mut arr = 4u32.to_le_bytes().to_vec();
    arr.extend((1u64 << 40).to_le_bytes());
    let e = open_err("huge-array", &gguf_bytes(0, 1, &kv("k", 9, &arr), 64));
    assert!(e.contains("does not fit"), "{e}");
    // Nested arrays, however small.
    let mut nested = 9u32.to_le_bytes().to_vec();
    nested.extend(1u64.to_le_bytes());
    nested.extend(9u32.to_le_bytes());
    nested.extend(1u64.to_le_bytes());
    nested.extend(4u32.to_le_bytes());
    nested.extend(1u64.to_le_bytes());
    nested.extend(7u32.to_le_bytes());
    let e = open_err("nested", &gguf_bytes(0, 1, &kv("k", 9, &nested), 128));
    assert!(e.contains("nested"), "{e}");
    // Unknown types, a bad alignment, a repeated key.
    let e = open_err("bad-type", &gguf_bytes(0, 1, &kv("k", 99, &[0; 8]), 64));
    assert!(e.contains("unknown"), "{e}");
    let e = open_err(
        "bad-alignment",
        &gguf_bytes(0, 1, &kv("general.alignment", 4, &3u32.to_le_bytes()), 64),
    );
    assert!(e.contains("alignment"), "{e}");
    let mut twice = kv("k", 4, &1u32.to_le_bytes());
    twice.extend(kv("k", 4, &2u32.to_le_bytes()));
    let e = open_err("repeated-key", &gguf_bytes(0, 2, &twice, 64));
    assert!(e.contains("twice"), "{e}");
    // A string that is not UTF-8.
    let e = open_err(
        "not-utf8",
        &gguf_bytes(0, 1, &kv("k", 8, &[2, 0, 0, 0, 0, 0, 0, 0, 0xc3, 0x28]), 64),
    );
    assert!(e.contains("UTF-8"), "{e}");
}

#[test]
fn a_header_past_the_memory_budget_is_refused() {
    // 2^28 one-byte array elements fit a (sparse) 256 MiB file but would
    // parse into several GiB of values.
    let mut b = gguf_bytes(0, 1, &[], 0);
    b.extend(1u64.to_le_bytes());
    b.push(b'k');
    b.extend(9u32.to_le_bytes());
    b.extend(0u32.to_le_bytes());
    b.extend((1u64 << 28).to_le_bytes());
    let dir =
        std::env::temp_dir().join(format!("lily-gguf-budget-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("budget.gguf");
    std::fs::write(&path, &b).unwrap();
    std::fs::File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(b.len() as u64 + (1 << 28))
        .unwrap();
    let r = Gguf::open(&path);
    std::fs::remove_dir_all(&dir).ok();
    let e = format!("{:#}", r.err().expect("accepted"));
    assert!(e.contains("more memory"), "{e}");
}

#[test]
fn inkling2_quant_types_row_bytes_and_values() {
    assert_eq!(GgmlType::Nvfp4.row_bytes(1152).unwrap(), 648);
    assert_eq!(GgmlType::Q2_0.row_bytes(1152).unwrap(), 324);
    assert_eq!(GgmlType::Iq2Xs.row_bytes(2304).unwrap(), 666);
    assert_eq!(GgmlType::Iq3Xxs.row_bytes(2304).unwrap(), 882);
    assert_eq!(GgmlType::Iq1S.row_bytes(2304).unwrap(), 450);
    assert_eq!(GgmlType::Iq4Xs.row_bytes(2304).unwrap(), 1224);

    // UE4M3 edge cases: 0 and 0x7f -> 0.0, 0x38 (exp=7, man=0 -> 1.0) -> 0.5.
    assert_eq!(ue4m3_to_f32(0), 0.0);
    assert_eq!(ue4m3_to_f32(0x7f), 0.0);
    assert_eq!(ue4m3_to_f32(0x38), 0.5);

    // Q2_0: d=2.0, byte 0xE4 = 0b11_10_01_00 -> [-1, 0, +1, +2] * 2.0
    let mut blk = vec![0u8; 18];
    blk[0..2].copy_from_slice(&half::f16::from_f32(2.0).to_bits().to_le_bytes());
    blk[2] = 0xe4;
    let mut out = vec![0.0f32; 64];
    dequantize(GgmlType::Q2_0, &blk, &mut out).unwrap();
    assert_eq!(&out[..4], &[-2.0, 0.0, 2.0, 4.0]);

    // NVFP4: sub-block 0 scale 0x38 (d=0.5), byte 0 = 0x73 (lo=3 -> 3*0.5=1.5, hi=7 -> 12*0.5=6.0).
    let mut nv = vec![0u8; 36];
    nv[0] = 0x38;
    nv[4] = 0x73;
    dequantize(GgmlType::Nvfp4, &nv, &mut out).unwrap();
    assert_eq!(out[0], 1.5);
    assert_eq!(out[8], 6.0);
}

/// One IQ3_S block with every output worked out by hand from ggml's layout:
/// `d`, 64 low index bytes, 8 bytes of ninth index bits, 32 sign bytes, and 4
/// scale bytes (a nibble per 32 values). A weight is `d * (1 + 2 * scale) * grid`.
#[test]
fn iq3_s_dequant_matches_hand_computed_block() {
    assert_eq!(GgmlType::from_id(21).unwrap(), GgmlType::Iq3S);
    assert_eq!(GgmlType::Iq3S.row_bytes(256).unwrap(), 110);
    assert_eq!(GgmlType::Iq3S.row_bytes(2304).unwrap(), 990);

    let mut blk = [0u8; 110];
    blk[0..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
    // Values 0..4: index 37, grid [9, 9, 3, 1].
    blk[2] = 37;
    // Values 4..8: low byte 37 and the ninth bit, index 293, grid [3, 11, 1, 7].
    blk[3] = 37;
    blk[66] = 0b10;
    // Values 32..36: low byte 90 and the ninth bit, index 346, grid [11, 7, 15, 7].
    blk[2 + 8] = 90;
    blk[66 + 1] = 0b1;
    // Values 252..256: low byte 254 and the ninth bit, index 510, grid [3, 7, 13, 15].
    blk[2 + 63] = 254;
    blk[66 + 7] = 0x80;
    // Values 1, 6, 35 and 255 are negative.
    blk[74] = (1 << 1) | (1 << 6);
    blk[74 + 4] = 1 << 3;
    blk[74 + 31] = 1 << 7;
    // Values 0..32: scale 2, 0.5 * 5 = 2.5. Values 32..64: scale 3, 0.5 * 7 = 3.5.
    blk[106] = 0x32;
    // Values 224..256: scale 1, 0.5 * 3 = 1.5.
    blk[106 + 3] = 0x10;

    // Index 0 is grid [1, 1, 1, 1], so the other values are the bare scales.
    let mut want = [0.5f32; 256];
    want[0..32].fill(2.5);
    want[32..64].fill(3.5);
    want[224..256].fill(1.5);
    want[0..8].copy_from_slice(&[22.5, -22.5, 7.5, 2.5, 7.5, 27.5, -2.5, 17.5]);
    want[32..36].copy_from_slice(&[38.5, 24.5, 52.5, -24.5]);
    want[252..256].copy_from_slice(&[4.5, 10.5, 19.5, -22.5]);

    let mut out = [0.0f32; 256];
    dequantize(GgmlType::Iq3S, &blk, &mut out).unwrap();
    assert_eq!(out, want);
}

#[test]
fn q5_1_and_iq1_m_dequant_and_row_bytes() {
    assert_eq!(GgmlType::from_id(7).unwrap(), GgmlType::Q5_1);
    assert_eq!(GgmlType::from_id(29).unwrap(), GgmlType::Iq1M);
    assert_eq!(GgmlType::Q5_1.row_bytes(2048).unwrap(), 1536);
    assert_eq!(GgmlType::Iq1M.row_bytes(2048).unwrap(), 448);

    // Q5_1: d=0.5, m=-1.25, qh sets bit 0 (val 0 hi-bit=1) and bit 17 (val 17 hi-bit=1),
    // qs[0] = 0x35 (lo=5 -> 5+16=21, hi=3 -> 3+0=3), qs[1] = 0xA2 (lo=2 -> 2, hi=10 -> 10+16=26).
    let mut q51 = vec![0u8; 24];
    q51[0..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
    q51[2..4].copy_from_slice(&half::f16::from_f32(-1.25).to_bits().to_le_bytes());
    let qh: u32 = (1u32 << 0) | (1u32 << 17);
    q51[4..8].copy_from_slice(&qh.to_le_bytes());
    q51[8] = 0x35;
    q51[9] = 0xA2;
    let mut out32 = vec![0.0f32; 32];
    dequantize(GgmlType::Q5_1, &q51, &mut out32).unwrap();
    assert_eq!(out32[0], 21.0 * 0.5 - 1.25);
    assert_eq!(out32[16], 3.0 * 0.5 - 1.25);
    assert_eq!(out32[1], 2.0 * 0.5 - 1.25);
    assert_eq!(out32[17], 26.0 * 0.5 - 1.25);

    // IQ1_M: 56 bytes = 32 qs + 16 qh + 8 scales (4 u16s).
    // Pack f16 d = 1.0 (0x3C00) into the top 4 bits of sc[0..4], with 3-bit scales
    // sc[0] low 12 bits = (s0=2) | (s1=5 << 3) | (s2=0 << 6) | (s3=7 << 9).
    let mut iq1m = vec![0u8; 56];
    let d_bits = half::f16::from_f32(1.0).to_bits();
    let sc0 = 2u16 | (5u16 << 3) | (7u16 << 9) | ((d_bits & 0xf) << 12);
    let sc1 = ((d_bits >> 4) & 0xf) << 12;
    let sc2 = ((d_bits >> 8) & 0xf) << 12;
    let sc3 = ((d_bits >> 12) & 0xf) << 12;
    for (i, sc) in [sc0, sc1, sc2, sc3].into_iter().enumerate() {
        iq1m[48 + 2 * i..48 + 2 * i + 2].copy_from_slice(&sc.to_le_bytes());
    }
    // Block 0, sub-pair 0 (values 0..16): qs[0]=0x23, qs[1]=0x45, qh[0] = (0b1_011) | (0b0_101 << 4).
    // Grid 0: idx = 0x23 | (3 << 8) = 0x323, delta = -0.125 (bit 3 of lo nibble = 1), dl = 1.0 * (2*2 + 1) = 5.0.
    // Grid 1: idx = 0x45 | (5 << 8) = 0x545, delta = +0.125 (bit 3 of hi nibble = 0), dl = 5.0.
    iq1m[0] = 0x23;
    iq1m[1] = 0x45;
    iq1m[32] = 0x0b | (0x05 << 4);
    let mut out256 = vec![0.0f32; 256];
    dequantize(GgmlType::Iq1M, &iq1m, &mut out256).unwrap();
    let grid0 = crate::gguf_tables::IQ1S_GRID[0x323];
    let grid1 = crate::gguf_tables::IQ1S_GRID[0x545];
    for j in 0..8 {
        let g0 = (((grid0 >> (8 * j)) & 0xff) as u8 as i8) as f32;
        let g1 = (((grid1 >> (8 * j)) & 0xff) as u8 as i8) as f32;
        assert_eq!(out256[j].to_bits(), (5.0f32 * (g0 - 0.125)).to_bits(), "val {j}");
        assert_eq!(
            out256[8 + j].to_bits(),
            (5.0f32 * (g1 + 0.125)).to_bits(),
            "val {}",
            8 + j
        );
    }
}

#[test]
fn q1_0_dequant_and_row_bytes() {
    assert_eq!(GgmlType::from_id(41).unwrap(), GgmlType::Q1_0);
    assert_eq!(GgmlType::Q1_0.block_values(), 128);
    assert_eq!(GgmlType::Q1_0.block_bytes(), 18);
    assert_eq!(GgmlType::Q1_0.name(), "Q1_0");
    assert_eq!(GgmlType::Q1_0.row_bytes(5120).unwrap(), 40 * 18);
    assert_eq!(GgmlType::Q1_0.row_bytes(2304).unwrap(), 18 * 18);
    assert!(GgmlType::Q1_0.row_bytes(64).is_err());

    let mut blk = vec![0u8; 18];
    let d = half::f16::from_f32(1.75);
    blk[0..2].copy_from_slice(&d.to_bits().to_le_bytes());
    for i in 0..16 {
        blk[2 + i] = (i as u8).wrapping_mul(0x35) ^ 0xA5;
    }
    let mut out = vec![0.0f32; 128];
    dequantize(GgmlType::Q1_0, &blk, &mut out).unwrap();
    let df = d.to_f32();
    for j in 0..128 {
        let bit = (blk[2 + j / 8] >> (j % 8)) & 1;
        let expected = if bit != 0 { df } else { -df };
        assert_eq!(out[j].to_bits(), expected.to_bits(), "val {j}");
    }
}

#[test]
fn multi_shard_gguf_merges_shards_and_reads_rows() {
    fn write_shard(
        split_no: u16,
        split_count: u16,
        tensor_name: &str,
        values: &[f32],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend(b"GGUF");
        out.extend(3u32.to_le_bytes());
        out.extend(1u64.to_le_bytes()); // n_tensors
        out.extend(2u64.to_le_bytes()); // n_kv: split.no, split.count
        for (k, v) in [("split.no", split_no), ("split.count", split_count)] {
            out.extend((k.len() as u64).to_le_bytes());
            out.extend(k.as_bytes());
            out.extend(2u32.to_le_bytes()); // U16
            out.extend(v.to_le_bytes());
        }
        out.extend((tensor_name.len() as u64).to_le_bytes());
        out.extend(tensor_name.as_bytes());
        out.extend(1u32.to_le_bytes()); // 1D
        out.extend((values.len() as u64).to_le_bytes());
        out.extend((GgmlType::F32 as u32).to_le_bytes());
        out.extend(0u64.to_le_bytes());
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for &v in values {
            out.extend(v.to_le_bytes());
        }
        out
    }

    let dir =
        std::env::temp_dir().join(format!("lily-multi-shard-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f1 = dir.join("model-00001-of-00002.gguf");
    let f2 = dir.join("model-00002-of-00002.gguf");
    std::fs::write(&f1, write_shard(0, 2, "a.weight", &[1.0, 2.0, 3.0, 4.0])).unwrap();
    std::fs::write(&f2, write_shard(1, 2, "b.weight", &[5.0, 6.0, 7.0, 8.0])).unwrap();

    let g = Gguf::open(&f1).unwrap();
    assert_eq!(g.shard_paths.len(), 2);
    assert_eq!(g.shard_path(0), f1.as_path());
    assert_eq!(g.shard_path(1), f2.as_path());
    let ta = g.require("a.weight").unwrap();
    let tb = g.require("b.weight").unwrap();
    assert_eq!(ta.shard, 0);
    assert_eq!(tb.shard, 1);
    assert_eq!(g.read_rows_f32(ta, 0..1).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(g.read_rows_f32(tb, 0..1).unwrap(), vec![5.0, 6.0, 7.0, 8.0]);

    std::fs::remove_dir_all(&dir).ok();
}
