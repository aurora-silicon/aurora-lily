use super::*;
use half::f16;

/// Independent GGML IQ4_XS reference decoder for 136-byte blocks of 256 weights.
fn ref_dequant_iq4_xs_row(row_bytes: &[u8], cols: usize) -> Vec<f32> {
    const KVALUES_IQ4NL: [i8; 16] =
        [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
    assert_eq!(KVALUES_IQ4NL, crate::gguf::KVALUES_IQ4NL);
    assert_eq!(cols % 256, 0);
    assert_eq!(row_bytes.len(), (cols / 256) * 136);
    let mut out = vec![0.0f32; cols];
    for (blk_idx, b) in row_bytes.chunks_exact(136).enumerate() {
        let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let scales_h = u16::from_le_bytes([b[2], b[3]]);
        let scales_l = &b[4..8];
        let qs = &b[8..136];
        for ib in 0..8 {
            let l_scale = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as u32
                | ((((scales_h >> (2 * ib)) & 3) as u32) << 4);
            let dl = d * (l_scale as f32 - 32.0);
            let base = blk_idx * 256 + ib * 32;
            for j in 0..16 {
                let byte = qs[ib * 16 + j];
                out[base + j] = dl * f32::from(KVALUES_IQ4NL[usize::from(byte & 0xf)]);
                out[base + j + 16] =
                    dl * f32::from(KVALUES_IQ4NL[usize::from(byte >> 4)]);
            }
        }
    }
    out
}

#[test]
fn paged_embed_iq4_xs_row_dequant_matches_reference_bit_for_bit() {
    // Inkling 2 Mini hidden width is 2304 (9 IQ4_XS blocks = 1224 bytes/row).
    let (rows, cols, offset) = (7usize, 2304usize, 96u64);
    let rb = GgmlType::Iq4Xs.row_bytes(cols).unwrap();
    assert_eq!(rb, 1224);

    let mut payload = vec![0u8; rows * rb];
    for (i, byte) in payload.iter_mut().enumerate() {
        *byte = ((i.wrapping_mul(37).wrapping_add(11)) & 0xff) as u8;
    }
    for (bi, blk) in payload.chunks_exact_mut(136).enumerate() {
        let scale = f16::from_f32(0.002 + (bi % 11) as f32 * 0.0015);
        blk[0..2].copy_from_slice(&scale.to_le_bytes());
        let sh: u16 = ((bi as u16).wrapping_mul(0x2d5b)) ^ 0x5a3c;
        blk[2..4].copy_from_slice(&sh.to_le_bytes());
    }

    let mut file_bytes = vec![0xaau8; offset as usize];
    file_bytes.extend_from_slice(&payload);
    file_bytes.extend_from_slice(&[0xbbu8; 32]);

    let path = std::env::temp_dir()
        .join(format!("lily-gguf-paged-embed-iq4xs-{}.bin", std::process::id()));
    std::fs::write(&path, &file_bytes).unwrap();
    let embed =
        PagedEmbed::open_typed(&path, offset, rows, cols, GgmlType::Iq4Xs).unwrap();
    assert_eq!(embed.ty(), GgmlType::Iq4Xs);
    assert_eq!(embed.rows(), rows);
    assert_eq!(embed.cols(), cols);
    assert_eq!(embed.row_bytes(), rb);

    // Include consecutive duplicate tokens (as in DFlash2 [anchor, mask, mask, ...]).
    let tokens = [6u32, 0, 3, 3, 3, 1, 6];
    let got = embed.read_rows_f32(&tokens).unwrap();
    assert_eq!(got.len(), tokens.len() * cols);
    for (i, &tok) in tokens.iter().enumerate() {
        let src = &payload[tok as usize * rb..(tok as usize + 1) * rb];
        let want = ref_dequant_iq4_xs_row(src, cols);
        let got_bits: Vec<u32> =
            got[i * cols..(i + 1) * cols].iter().map(|v| v.to_bits()).collect();
        let want_bits: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_bits, want_bits, "IQ4_XS mismatch at slot {i} token {tok}");
    }
    assert!(embed.read_rows_f32(&[rows as u32]).is_err());
    assert!(embed.read_rows_f32(&[]).unwrap().is_empty());
    assert!(embed.read_rows(usize::MAX, 1).is_err());

    std::fs::remove_file(&path).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn paged_embed_fill_f32_matches_inkling2_gpu_embed_iq4_xs() {
    use crate::kernels::glm53::QWeight;
    use crate::kernels::inkling2 as ik;
    use crate::metal::MetalContext;

    let ctx = MetalContext::new().unwrap();
    let (rows, cols, offset) = (8usize, 2304usize, 64u64);
    let rb = GgmlType::Iq4Xs.row_bytes(cols).unwrap();
    let mut payload = vec![0u8; rows * rb];
    for (i, byte) in payload.iter_mut().enumerate() {
        *byte = ((i.wrapping_mul(53).wrapping_add(19)) & 0xff) as u8;
    }
    for (bi, blk) in payload.chunks_exact_mut(136).enumerate() {
        let scale = f16::from_f32(0.001 + (bi % 9) as f32 * 0.002);
        blk[0..2].copy_from_slice(&scale.to_le_bytes());
        let sh: u16 = ((bi as u16).wrapping_mul(0x1f3d)) ^ 0x3c69;
        blk[2..4].copy_from_slice(&sh.to_le_bytes());
    }

    let mut file_bytes = vec![0x55u8; offset as usize];
    file_bytes.extend_from_slice(&payload);
    let path = std::env::temp_dir()
        .join(format!("lily-gguf-paged-embed-gpu-{}.bin", std::process::id()));
    std::fs::write(&path, &file_bytes).unwrap();

    let paged =
        PagedEmbed::open_typed(&path, offset, rows, cols, GgmlType::Iq4Xs).unwrap();
    let qw = QWeight::from_bytes(&ctx, &payload, GgmlType::Iq4Xs, cols, rows).unwrap();
    let tokens = [7u32, 2, 2, 0, 5];
    let ids = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&tokens),
        &[tokens.len()],
        DType::U32,
    )
    .unwrap();
    let gpu_out = Tensor::zeros(&ctx, &[tokens.len(), cols], DType::F32).unwrap();
    let paged_out = Tensor::zeros(&ctx, &[tokens.len(), cols], DType::F32).unwrap();

    let pass = ctx.begin().unwrap();
    ik::embed(&ctx, &pass, &ids, &qw, &gpu_out, tokens.len()).unwrap();
    pass.commit_wait().unwrap();
    paged.fill_f32(&tokens, &paged_out).unwrap();

    let gpu_vals: &[f32] = bytemuck::cast_slice(gpu_out.contents());
    let paged_vals: &[f32] = bytemuck::cast_slice(paged_out.contents());
    assert_eq!(gpu_vals.len(), paged_vals.len());
    for (i, (&g, &p)) in gpu_vals.iter().zip(paged_vals).enumerate() {
        assert_eq!(
            g.to_bits(),
            p.to_bits(),
            "GPU vs PagedEmbed IQ4_XS mismatch at elem {i}: gpu={g} paged={p}"
        );
    }
    std::fs::remove_file(&path).unwrap();
}
