use half::bf16;

use super::*;
use crate::metal::MetalContext;

/// Rows staged from the file are the table's rows, bit for bit, in token
/// order (repeats too), and an id past the table is refused.
#[test]
fn paged_rows_are_the_files_rows() {
    let ctx = MetalContext::new().expect("metal context");
    let (rows, cols, offset) = (37usize, 24usize, 100u64);
    let values: Vec<u16> = (0..rows * cols)
        .map(|i| bf16::from_f32(i as f32 * 0.25 - 50.0).to_bits())
        .collect();
    let mut bytes = vec![0xabu8; offset as usize];
    bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    bytes.extend([0xcdu8; 64]);
    let path = std::env::temp_dir()
        .join(format!("lily-paged-embed-{}.bin", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let table = PagedEmbed::open(&path, offset, rows, cols).unwrap();
    let tokens = [5u32, 0, 36, 5, 17];
    let out = Tensor::zeros(&ctx, &[8 * cols], DType::BF16).unwrap();
    table.fill(&tokens, &out).unwrap();
    let got: Vec<u16> =
        out.to_f32().unwrap().iter().map(|v| bf16::from_f32(*v).to_bits()).collect();
    for (i, &t) in tokens.iter().enumerate() {
        let t = t as usize;
        assert_eq!(
            got[i * cols..(i + 1) * cols],
            values[t * cols..(t + 1) * cols],
            "token {t}"
        );
    }
    assert!(got[tokens.len() * cols..].iter().all(|&v| v == 0), "past the staged rows");
    assert!(table.fill(&[37], &out).is_err(), "id past the table");
    assert_eq!(
        table.read_rows(3, 2).unwrap(),
        bytes[offset as usize + 3 * cols * 2..][..2 * cols * 2]
    );
    std::fs::remove_file(&path).unwrap();
}

/// Quantized paged embeddings (`Q8_0`, `Q4_K`, `IQ4_NL`) read their native
/// row bytes and CPU-dequantize into BF16 identically to `gguf::dequantize`.
#[test]
fn typed_paged_embed_dequants_quantized_rows_to_bf16() {
    use crate::gguf::{GgmlType, dequantize};
    use half::f16;

    let ctx = MetalContext::new().expect("metal context");
    let (rows, cols, offset) = (9usize, 256usize, 64u64);
    for (idx, ty) in
        [GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Iq4Nl].into_iter().enumerate()
    {
        let rb = ty.row_bytes(cols).unwrap();
        let mut payload = vec![0u8; rows * rb];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i * 29 + idx * 17 + 3) & 0xff) as u8;
        }
        let bb = ty.block_bytes();
        for (bi, blk) in payload.chunks_exact_mut(bb).enumerate() {
            let s =
                f16::from_f32(0.01 + (bi % 5) as f32 * 0.004).to_bits().to_le_bytes();
            blk[0..2].copy_from_slice(&s);
            if ty == GgmlType::Q4K {
                blk[2..4].copy_from_slice(&s);
            }
        }
        let mut bytes = vec![0x55u8; offset as usize];
        bytes.extend(&payload);
        let path = std::env::temp_dir()
            .join(format!("lily-paged-embed-typed-{}-{idx}.bin", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let table = PagedEmbed::open_typed(&path, offset, rows, cols, ty).unwrap();
        assert_eq!(table.ty(), ty);
        let tokens = [0u32, 8, 3, 8];
        let out = Tensor::zeros(&ctx, &[tokens.len() * cols], DType::BF16).unwrap();
        table.fill(&tokens, &out).unwrap();
        let got: Vec<u16> = out
            .to_f32()
            .unwrap()
            .iter()
            .map(|v| bf16::from_f32(*v).to_bits())
            .collect();
        let mut want_f32 = vec![0.0f32; cols];
        for (i, &tok) in tokens.iter().enumerate() {
            let src = &payload[tok as usize * rb..(tok as usize + 1) * rb];
            dequantize(ty, src, &mut want_f32).unwrap();
            let want: Vec<u16> =
                want_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
            assert_eq!(got[i * cols..(i + 1) * cols], want[..], "{ty:?} token {tok}");
        }
        assert_eq!(table.read_rows(2, 2).unwrap(), payload[2 * rb..4 * rb]);
        std::fs::remove_file(&path).unwrap();
    }
}

// Note: the two ignored Q2 end-to-end tests from origin/main depended on the
// removed `crate::qwen4exp::model::Qwen4ExpModel` / `LayerState` API and are
// omitted here pending a GraphModel harness port.
