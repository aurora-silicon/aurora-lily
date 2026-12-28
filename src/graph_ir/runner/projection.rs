//! Linear route selection, scratch requirements and dispatch for graph and MTP passes.
//! Keep host fallbacks beside the GPU dispatch that decides when to flush.

use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn gdn_f32_proj_gpu_ok(
    ctx: &MetalContext,
    w: &LinearWeights,
    x: &Tensor,
    m: usize,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
    proj_bf16_elems: usize,
) -> bool {
    if linear_uses_gpu_for(ctx, w, x, m, DType::F32, scratch_bytes, f32_scratch_elems) {
        return true;
    }
    matches!(w, LinearWeights::Affine(_))
        && m > skinny::DENSE_SMALLM_THRESHOLD
        && linear_uses_gpu_for(
            ctx,
            w,
            x,
            m,
            DType::BF16,
            scratch_bytes,
            f32_scratch_elems,
        )
        && proj_bf16_elems >= m.saturating_mul(w.out_features())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_gdn_f32_proj(
    ctx: &MetalContext,
    p: &ComputePass<'_>,
    w: &LinearWeights,
    inp: &Tensor,
    dst_f32: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
    proj_bf16: &Tensor,
) -> Result<bool> {
    if linear_uses_gpu_for(
        ctx,
        w,
        inp,
        m,
        DType::F32,
        dequant_scratch.byte_len(),
        f32_gemm_scratch.numel(),
    ) {
        dispatch_linear(ctx, p, w, inp, dst_f32, m, dequant_scratch, f32_gemm_scratch)?;
        return Ok(linear_uses_dequant_scratch(
            ctx,
            w,
            inp,
            m,
            DType::F32,
            dequant_scratch.byte_len(),
            f32_gemm_scratch.numel(),
        ));
    }
    let out_f = w.out_features();
    let bf_view = proj_bf16.view(0, &[m, out_f])?;
    dispatch_linear(ctx, p, w, inp, &bf_view, m, dequant_scratch, f32_gemm_scratch)?;
    p.level_barrier(&[&bf_view])?;
    crate::kernels::dflash2::cast_bf16_to_f32(ctx, p, &bf_view, dst_f32, m * out_f)?;
    p.level_barrier(&[dst_f32, &bf_view])?;
    Ok(false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GgufRoute {
    Gemv,
    Glm53Bx,
    Glm53BxToBf16,
    #[cfg(target_os = "linux")]
    I8Q4k,
    #[cfg(target_os = "linux")]
    I8Q8_0,
    DequantBf16Gemm,
    Sgemm,
    Bf16Gemm,
}

pub(super) fn route_uses_dequant_scratch(route: GgufRoute) -> bool {
    match route {
        GgufRoute::DequantBf16Gemm => true,
        #[cfg(target_os = "linux")]
        GgufRoute::I8Q4k | GgufRoute::I8Q8_0 => true,
        _ => false,
    }
}

pub(super) fn route_uses_f32_scratch(route: GgufRoute) -> bool {
    matches!(route, GgufRoute::Glm53BxToBf16)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn linear_uses_dequant_scratch(
    ctx: &MetalContext,
    w: &LinearWeights,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
) -> bool {
    match w {
        LinearWeights::Affine(_) => m > skinny::DENSE_SMALLM_THRESHOLD,
        LinearWeights::Gguf(gw) => {
            gw.parts.len() == 1
                && qweight_route(
                    ctx,
                    &gw.parts[0],
                    x,
                    m,
                    out_dtype,
                    scratch_bytes,
                    f32_scratch_elems,
                )
                .is_some_and(route_uses_dequant_scratch)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn linear_uses_f32_scratch(
    ctx: &MetalContext,
    w: &LinearWeights,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
) -> bool {
    match w {
        LinearWeights::Affine(_) => false,
        LinearWeights::Gguf(gw) => {
            gw.parts.len() == 1
                && qweight_route(
                    ctx,
                    &gw.parts[0],
                    x,
                    m,
                    out_dtype,
                    scratch_bytes,
                    f32_scratch_elems,
                )
                .is_some_and(route_uses_f32_scratch)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gguf_part_if_gemv<'a>(
    ctx: &MetalContext,
    w: &'a LinearWeights,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
) -> Option<&'a QWeight> {
    let LinearWeights::Gguf(gw) = w else {
        return None;
    };
    let [q] = gw.parts.as_slice() else {
        return None;
    };
    (qweight_route(ctx, q, x, m, out_dtype, scratch_bytes, f32_scratch_elems)
        == Some(GgufRoute::Gemv))
    .then_some(q)
}

pub(super) fn dispatch_gguf_gemv_grouped(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    sets: &[(&QWeight, &Tensor)],
    m: usize,
) -> Result<()> {
    let mut done = vec![false; sets.len()];
    let mut group: Vec<(&QWeight, &Tensor)> = Vec::with_capacity(4);
    for i in 0..sets.len() {
        if done[i] {
            continue;
        }
        group.clear();
        let (w0, _y0) = sets[i];
        let key = (w0.ty, w0.layout, w0.cols, w0.row_bytes);
        for j in i..sets.len() {
            if done[j] {
                continue;
            }
            let (wj, yj) = sets[j];
            if (wj.ty, wj.layout, wj.cols, wj.row_bytes) == key {
                done[j] = true;
                group.push((wj, yj));
                if group.len() == 4 {
                    break;
                }
            }
        }
        if group.len() == 1 {
            qwen_gguf::gemv(ctx, pass, group[0].0, x, group[0].1, m)?;
        } else {
            qwen_gguf::gemv_sets(ctx, pass, x, &group, m, w0.cols, None)?;
        }
    }
    crate::lora::apply_lora_qweight_sets(ctx, pass, sets, x, m)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn qweight_route(
    ctx: &MetalContext,
    q: &QWeight,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
) -> Option<GgufRoute> {
    if m == 0
        || x.dtype() != DType::BF16
        || !matches!(out_dtype, DType::BF16 | DType::F32)
    {
        return None;
    }
    let gemv_ty_ok = matches!(
        q.ty,
        GgmlType::Bf16
            | GgmlType::F16
            | GgmlType::F32
            | GgmlType::Q8_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq4Nl
    );
    if m <= qwen_gguf::GEMV_MAX_ROWS_CMAT
        && gemv_ty_ok
        && q.rows > 0
        && q.cols > 0
        && q.cols.is_multiple_of(32)
        && qwen_gguf::gemv_supports_part(ctx, q, x, m)
    {
        return Some(GgufRoute::Gemv);
    }
    if q.ty == GgmlType::Bf16
        && out_dtype == DType::BF16
        && q.rows > 0
        && q.cols > 0
        && q.row_bytes == q.cols * 2
    {
        // On non-matrix-unit GPUs without BF16 8x8 matrix ops (M1/M2 G13/G14),
        // route multi-row BF16 prompt projections through the FP16-operand
        // tiled `qg_sgemm_bf16` kernel (2x FP16 FMA throughput with automatic
        // exact-FP32 overflow/subnormal fallback) instead of FP32 scalar GEMM.
        #[cfg(target_os = "linux")]
        if !ctx.matrix_units()
            && !ctx.matrix8_bf16()
            && m > qwen_gguf::GEMV_MAX_ROWS_CMAT
            && q.cols.is_multiple_of(32)
        {
            return Some(GgufRoute::Sgemm);
        }
        return Some(GgufRoute::Bf16Gemm);
    }
    if ctx.matrix_units() && m > qwen_gguf::GEMV_MAX_ROWS_CMAT {
        if out_dtype == DType::F32
            && q.rows > 0
            && q.cols > 0
            && q.cols.is_multiple_of(64)
            && q.layout == glm53::QWeightLayout::RowMajor
            && glm53::gemm_bx_takes(q)
        {
            return Some(GgufRoute::Glm53Bx);
        }
        if out_dtype == DType::BF16 && q.rows > 0 && q.cols > 0 {
            #[cfg(target_os = "linux")]
            let i8_q4k_ok = q.ty == GgmlType::Q4K
                && q.layout == glm53::QWeightLayout::RowMajor
                && qwen_gguf::i8_q4k_dense_enabled(ctx)
                && q.cols.is_multiple_of(256)
                && q.t.binding().1.is_multiple_of(2)
                && qwen_gguf::gemm_q4_k_i8_scratch_bytes(m, q.cols)
                    .is_some_and(|need| scratch_bytes >= need);
            #[cfg(target_os = "linux")]
            {
                if i8_q4k_ok && qwen_gguf::i8_q4k_force_before_bx() {
                    return Some(GgufRoute::I8Q4k);
                }
                if q.ty == GgmlType::Q8_0
                    && qwen_gguf::i8_dense_enabled(ctx)
                    && q.cols.is_multiple_of(32)
                    && qwen_gguf::gemm_q8_0_i8_scratch_bytes(m, q.cols)
                        .is_some_and(|need| scratch_bytes >= need)
                {
                    return Some(GgufRoute::I8Q8_0);
                }
            }
            if glm53::gemm_bx_takes(q)
                && q.cols.is_multiple_of(64)
                && q.layout == glm53::QWeightLayout::RowMajor
                && 2 * m < q.cols
                && m.checked_mul(q.rows).is_some_and(|need| f32_scratch_elems >= need)
            {
                return Some(GgufRoute::Glm53BxToBf16);
            }
            #[cfg(target_os = "linux")]
            if i8_q4k_ok {
                return Some(GgufRoute::I8Q4k);
            }
            if matches!(
                q.ty,
                GgmlType::Q8_0
                    | GgmlType::F16
                    | GgmlType::F32
                    | GgmlType::Bf16
                    | GgmlType::Q4K
                    | GgmlType::Q5K
                    | GgmlType::Q6K
                    | GgmlType::Iq4Nl
                    | GgmlType::Q5_1
            ) && q.cols.is_multiple_of(32)
                && q.rows
                    .checked_mul(q.cols)
                    .and_then(|e| e.checked_mul(2))
                    .is_some_and(|need| scratch_bytes >= need)
            {
                return Some(GgufRoute::DequantBf16Gemm);
            }
        }
    }
    if qwen_gguf::sgemm_supports_type(q.ty)
        && q.rows > 0
        && q.cols > 0
        && q.cols.is_multiple_of(32)
    {
        return Some(GgufRoute::Sgemm);
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_qweight(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
) -> Result<GgufRoute> {
    let route = qweight_route(
        ctx,
        q,
        x,
        m,
        y.dtype(),
        dequant_scratch.byte_len(),
        f32_gemm_scratch.numel(),
    );
    let chosen = match route {
        Some(GgufRoute::Gemv) => {
            qwen_gguf::gemv(ctx, pass, q, x, y, m)?;
            GgufRoute::Gemv
        }
        Some(GgufRoute::Glm53Bx) => {
            glm53::gemm_bx(ctx, pass, q, x, y, m)?;
            GgufRoute::Glm53Bx
        }
        Some(GgufRoute::Glm53BxToBf16) => {
            let tmp = f32_gemm_scratch.view(0, &[m * q.rows])?;
            glm53::gemm_bx(ctx, pass, q, x, &tmp, m)?;
            pass.level_barrier(&[&tmp])?;
            elementwise::cast_f32_to_bf16(ctx, pass, &tmp, y)?;
            GgufRoute::Glm53BxToBf16
        }
        #[cfg(target_os = "linux")]
        Some(GgufRoute::I8Q4k) => {
            let x2 = x.view(0, &[m, q.cols])?;
            qwen_gguf::gemm_q4_k_i8_sets(
                ctx,
                pass,
                &x2,
                &[(std::slice::from_ref(q), y)],
                dequant_scratch,
            )?;
            GgufRoute::I8Q4k
        }
        #[cfg(target_os = "linux")]
        Some(GgufRoute::I8Q8_0) => {
            let x2 = x.view(0, &[m, q.cols])?;
            qwen_gguf::gemm_q8_0_i8_sets(
                ctx,
                pass,
                &x2,
                &[(std::slice::from_ref(q), y)],
                dequant_scratch,
            )?;
            GgufRoute::I8Q8_0
        }
        Some(GgufRoute::DequantBf16Gemm) => {
            let x2 = x.view(0, &[m, q.cols])?;
            let staged = dequant_scratch.view(0, &[q.rows, q.cols])?;
            qwen_gguf::dequant_bf16(ctx, pass, q, &staged)?;
            pass.level_barrier(&[&staged])?;
            gemm::gemm_bf16_nt_prefill(ctx, pass, &x2, &staged, y)?;
            GgufRoute::DequantBf16Gemm
        }
        Some(GgufRoute::Sgemm) => {
            qwen_gguf::sgemm_part(ctx, pass, x, q, y, m, q.cols, q.rows, 0)?;
            GgufRoute::Sgemm
        }
        Some(GgufRoute::Bf16Gemm) => {
            let x2 = x.view(0, &[m, q.cols])?;
            gemm::gemm_bf16_nt_raw(ctx, pass, &x2, q, y)?;
            GgufRoute::Bf16Gemm
        }
        None => bail!(
            "no GPU route for GGUF {:?} [{}, {}] m={m} out={:?}",
            q.ty,
            q.rows,
            q.cols,
            y.dtype()
        ),
    };
    if let Some(ref lora) = q.lora {
        crate::lora::apply_lora_single(ctx, pass, lora, x, y, m, q.cols, q.rows)?;
    }
    Ok(chosen)
}

/// Returns true when [`dispatch_linear`] encodes GPU kernels into `pass`
/// without reading `x` or writing `y` on the host.
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_uses_gpu_for(
    ctx: &MetalContext,
    w: &LinearWeights,
    x: &Tensor,
    m: usize,
    out_dtype: DType,
    scratch_bytes: usize,
    f32_scratch_elems: usize,
) -> bool {
    match w {
        LinearWeights::Affine(_) => {
            if x.dtype() != DType::BF16 {
                return false;
            }
            if m <= skinny::DENSE_SMALLM_THRESHOLD {
                matches!(out_dtype, DType::BF16 | DType::F32)
            } else {
                out_dtype == DType::BF16
            }
        }
        LinearWeights::Gguf(gw) => {
            gw.parts.len() == 1
                && qweight_route(
                    ctx,
                    &gw.parts[0],
                    x,
                    m,
                    out_dtype,
                    scratch_bytes,
                    f32_scratch_elems,
                )
                .is_some()
        }
    }
}

pub(super) fn dispatch_linear_host(
    w: &LinearWeights,
    x: &Tensor,
    y: &Tensor,
    m: usize,
) -> Result<()> {
    let LinearWeights::Gguf(gw) = w else {
        bail!("host linear fallback called on non-GGUF weight");
    };
    let x_f = x.to_f32()?;
    let k = gw.in_features();
    let total_out = gw.out_features();
    let mut y_f = vec![0.0f32; m * total_out];
    let mut row_off = 0usize;
    for q in &gw.parts {
        let mut w_row = vec![0.0f32; q.cols];
        for r in 0..q.rows {
            let start = r * q.row_bytes;
            gguf::dequantize(
                q.ty,
                &q.t.raw_bytes()[start..start + q.row_bytes],
                &mut w_row,
            )?;
            for t in 0..m {
                let xr = &x_f[t * k..(t + 1) * k];
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc += xr[c] * w_row[c];
                }
                y_f[t * total_out + row_off + r] = acc;
            }
        }
        if let Some(ref lora) = q.lora {
            crate::lora::apply_lora_host(
                lora, &x_f, &mut y_f, m, k, row_off, total_out,
            )?;
        }
        row_off += q.rows;
    }
    if y.dtype() == DType::F32 {
        y.write_bytes(bytemuck::cast_slice(&y_f))
    } else {
        let y_bf: Vec<bf16> = y_f.into_iter().map(bf16::from_f32).collect();
        y.write_bytes(bytemuck::cast_slice(&y_bf))
    }
}

fn dispatch_linear_affine_base(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qw: &QuantWeights,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
) -> Result<()> {
    if m == 1 {
        quant::gemv_quant(ctx, pass, qw, x, y)
    } else if m <= skinny::DENSE_SMALLM_THRESHOLD {
        let x2 = x.view(0, &[m, qw.in_features()])?;
        #[cfg(target_os = "linux")]
        match qw.mode() {
            QuantMode::Mxfp8 => {
                return mlx_ext::mlx_gemv_mxfp8(
                    ctx,
                    pass,
                    &qw.codes,
                    &qw.scales,
                    qw.in_features(),
                    qw.out_features(),
                    &x2,
                    y,
                );
            }
            QuantMode::Affine if matches!(qw.bits, 2 | 3 | 5 | 6) => {
                return mlx_ext::mlx_gemv_ext(
                    ctx,
                    pass,
                    &qw.codes,
                    &qw.scales,
                    &qw.biases,
                    qw.bits,
                    qw.group_size,
                    qw.in_features(),
                    qw.out_features(),
                    &x2,
                    y,
                );
            }
            _ => {}
        }
        match qw.bits {
            4 if qw.mode() == QuantMode::Affine => {
                skinny::gemm_skinny_q4_nt(ctx, pass, &x2, qw, y)
            }
            8 if qw.mode() == QuantMode::Affine => {
                skinny::gemm_skinny_q8_nt(ctx, pass, &x2, qw, y)
            }
            other => bail!("unsupported quantized linear {:?} {other}-bit", qw.mode()),
        }
    } else {
        let x2 = x.view(0, &[m, qw.in_features()])?;
        #[cfg(target_os = "linux")]
        if m >= 128
            && qw.out_features() >= 512
            && quant::affine_i8_dense_enabled(ctx)
            && quant::affine_i8_dense_takes(&x2, qw, y)
            && quant::i8_b_qs_scratch_bytes(m, qw.in_features())
                .is_some_and(|need| dequant_scratch.byte_len() >= need)
        {
            return quant::gemm_quant_i8_nt(ctx, pass, &x2, qw, y, dequant_scratch);
        }
        quant::gemm_quant_bf16_nt(ctx, pass, &x2, qw, y, dequant_scratch)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_linear(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &LinearWeights,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
) -> Result<()> {
    match w {
        LinearWeights::Affine(qw) => {
            dispatch_linear_affine_base(ctx, pass, qw, x, y, m, dequant_scratch)?;
            if let Some(ref lora) = qw.lora {
                crate::lora::apply_lora_single(
                    ctx,
                    pass,
                    lora,
                    x,
                    y,
                    m,
                    qw.in_features(),
                    qw.out_features(),
                )?;
            }
            Ok(())
        }
        LinearWeights::Gguf(gw) => {
            if gw.parts.len() == 1
                && qweight_route(
                    ctx,
                    &gw.parts[0],
                    x,
                    m,
                    y.dtype(),
                    dequant_scratch.byte_len(),
                    f32_gemm_scratch.numel(),
                )
                .is_some()
            {
                return dispatch_qweight(
                    ctx,
                    pass,
                    &gw.parts[0],
                    x,
                    y,
                    m,
                    dequant_scratch,
                    f32_gemm_scratch,
                )
                .map(|_| ());
            }
            // Exact host fallback for multi-part fused GGUF linears or types
            // outside the native GEMV/SGEMM/BF16-GEMM fast paths (callers that
            // hold an open pass check `linear_uses_gpu_for` and flush before
            // calling `dispatch_linear_host`).
            dispatch_linear_host(w, x, y, m)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_fused_linear_pass<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    mut pending: Option<&mut std::collections::VecDeque<crate::metal::PendingPass<'a>>>,
    weight: &LinearWeights,
    inp: &Tensor,
    out_tensors: &[Tensor],
    total_out: usize,
    m: usize,
    exec: &ExecScratch,
) -> Result<()> {
    let scratch_bytes = exec.dequant_scratch.byte_len();
    let f32_scratch_elems = exec.f32_gemm_scratch.numel();
    if let LinearWeights::Gguf(gw) = weight
        && gw.parts.len() == out_tensors.len()
        && gw.parts.iter().zip(out_tensors).all(|(part, dst)| {
            qweight_route(
                ctx,
                part,
                inp,
                m,
                dst.dtype(),
                scratch_bytes,
                f32_scratch_elems,
            )
            .is_some()
        })
    {
        let p = open_pass(ctx, pass)?;
        let all_gemv = m <= qwen_gguf::GEMV_MAX_ROWS_CMAT
            && gw.parts.iter().zip(out_tensors).all(|(part, dst)| {
                qweight_route(
                    ctx,
                    part,
                    inp,
                    m,
                    dst.dtype(),
                    scratch_bytes,
                    f32_scratch_elems,
                ) == Some(GgufRoute::Gemv)
            });
        let dispatched_grouped = if all_gemv {
            let sets: Vec<(&QWeight, &Tensor)> =
                gw.parts.iter().zip(out_tensors).collect();
            dispatch_gguf_gemv_grouped(ctx, p, inp, &sets, m)?;
            true
        } else {
            false
        };
        #[cfg(target_os = "linux")]
        let dispatched_i8 = if !dispatched_grouped
            && ctx.matrix_units()
            && m > qwen_gguf::GEMV_MAX_ROWS_CMAT
        {
            let mut q4k_sets: Vec<(&[QWeight], &Tensor)> = Vec::new();
            let mut q8_sets: Vec<(&[QWeight], &Tensor)> = Vec::new();
            let mut other_parts: Vec<(&QWeight, &Tensor)> = Vec::new();
            for (part, dst) in gw.parts.iter().zip(out_tensors) {
                match qweight_route(
                    ctx,
                    part,
                    inp,
                    m,
                    dst.dtype(),
                    scratch_bytes,
                    f32_scratch_elems,
                ) {
                    Some(GgufRoute::I8Q4k) => {
                        q4k_sets.push((std::slice::from_ref(part), dst));
                    }
                    Some(GgufRoute::I8Q8_0) => {
                        q8_sets.push((std::slice::from_ref(part), dst));
                    }
                    _ => other_parts.push((part, dst)),
                }
            }
            if !q4k_sets.is_empty() || !q8_sets.is_empty() {
                if !q4k_sets.is_empty() {
                    qwen_gguf::gemm_q4_k_i8_sets(
                        ctx,
                        p,
                        inp,
                        &q4k_sets,
                        &exec.dequant_scratch,
                    )?;
                    let lora_pairs: Vec<(&QWeight, &Tensor)> =
                        q4k_sets.iter().map(|&(parts, dst)| (&parts[0], dst)).collect();
                    crate::lora::apply_lora_qweight_sets(ctx, p, &lora_pairs, inp, m)?;
                    if !q8_sets.is_empty() || !other_parts.is_empty() {
                        p.level_barrier(&[&exec.dequant_scratch])?;
                    }
                }
                if !q8_sets.is_empty() {
                    qwen_gguf::gemm_q8_0_i8_sets(
                        ctx,
                        p,
                        inp,
                        &q8_sets,
                        &exec.dequant_scratch,
                    )?;
                    let lora_pairs: Vec<(&QWeight, &Tensor)> =
                        q8_sets.iter().map(|&(parts, dst)| (&parts[0], dst)).collect();
                    crate::lora::apply_lora_qweight_sets(ctx, p, &lora_pairs, inp, m)?;
                    if !other_parts.is_empty() {
                        p.level_barrier(&[&exec.dequant_scratch])?;
                    }
                }
                let last_idx = other_parts.len().saturating_sub(1);
                for (i, &(part, dst)) in other_parts.iter().enumerate() {
                    let route = dispatch_qweight(
                        ctx,
                        p,
                        part,
                        inp,
                        dst,
                        m,
                        &exec.dequant_scratch,
                        &exec.f32_gemm_scratch,
                    )?;
                    if i < last_idx {
                        if route_uses_f32_scratch(route) {
                            p.level_barrier(&[dst, &exec.f32_gemm_scratch])?;
                        } else if route_uses_dequant_scratch(route) {
                            p.level_barrier(&[dst, &exec.dequant_scratch])?;
                        }
                    }
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        #[cfg(not(target_os = "linux"))]
        let dispatched_i8 = false;
        let all_bx_bf16 = !dispatched_grouped
            && !dispatched_i8
            && ctx.matrix_units()
            && m > qwen_gguf::GEMV_MAX_ROWS_CMAT
            && m.checked_mul(total_out)
                .is_some_and(|need| exec.f32_gemm_scratch.numel() >= need)
            && gw.parts.iter().zip(out_tensors).all(|(part, dst)| {
                qweight_route(
                    ctx,
                    part,
                    inp,
                    m,
                    dst.dtype(),
                    scratch_bytes,
                    f32_scratch_elems,
                ) == Some(GgufRoute::Glm53BxToBf16)
            });
        let dispatched_bx_bf16 = if all_bx_bf16 {
            let mut tmps = Vec::with_capacity(gw.parts.len());
            let mut off = 0usize;
            for part in &gw.parts {
                let elems = m * part.rows;
                let tmp = exec.f32_gemm_scratch.view(off, &[elems])?;
                glm53::gemm_bx(ctx, p, part, inp, &tmp, m)?;
                tmps.push(tmp);
                off += elems;
            }
            p.level_barrier(&[&exec.f32_gemm_scratch])?;
            for (tmp, dst) in tmps.iter().zip(out_tensors) {
                elementwise::cast_f32_to_bf16(ctx, p, tmp, dst)?;
            }
            let lora_pairs: Vec<(&QWeight, &Tensor)> =
                gw.parts.iter().zip(out_tensors).collect();
            crate::lora::apply_lora_qweight_sets(ctx, p, &lora_pairs, inp, m)?;
            true
        } else {
            false
        };
        if !dispatched_grouped && !dispatched_i8 && !dispatched_bx_bf16 {
            let last_idx = gw.parts.len().saturating_sub(1);
            for (i, (part, dst)) in gw.parts.iter().zip(out_tensors).enumerate() {
                let route = dispatch_qweight(
                    ctx,
                    p,
                    part,
                    inp,
                    dst,
                    m,
                    &exec.dequant_scratch,
                    &exec.f32_gemm_scratch,
                )?;
                if i < last_idx {
                    if route_uses_f32_scratch(route) {
                        p.level_barrier(&[dst, &exec.f32_gemm_scratch])?;
                    } else if route_uses_dequant_scratch(route) {
                        p.level_barrier(&[dst, &exec.dequant_scratch])?;
                    }
                }
            }
        }
        return p.memory_barrier();
    }
    let fused_out = exec.fused_scratch.view(0, &[m, total_out])?;
    let dst_refs: Vec<&Tensor> = out_tensors.iter().collect();
    if linear_uses_gpu_for(
        ctx,
        weight,
        inp,
        m,
        DType::BF16,
        scratch_bytes,
        f32_scratch_elems,
    ) {
        let p = open_pass(ctx, pass)?;
        dispatch_linear(
            ctx,
            p,
            weight,
            inp,
            &fused_out,
            m,
            &exec.dequant_scratch,
            &exec.f32_gemm_scratch,
        )?;
        p.level_barrier(&[&fused_out])?;
        if (2..=4).contains(&dst_refs.len()) {
            elementwise::split_cols_bf16(ctx, p, &fused_out, &dst_refs)?;
            p.memory_barrier()
        } else {
            flush_pass_and_pending(pass, &mut pending)?;
            split_cols_host(&fused_out, &dst_refs, m)
        }
    } else {
        flush_pass_and_pending(pass, &mut pending)?;
        dispatch_linear_host(weight, inp, &fused_out, m)?;
        split_cols_host(&fused_out, &dst_refs, m)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_linear_pass<'a>(
    ctx: &'a MetalContext,
    pass: &mut Option<ComputePass<'a>>,
    w: &LinearWeights,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    dequant_scratch: &Tensor,
    f32_gemm_scratch: &Tensor,
) -> Result<()> {
    if linear_uses_gpu_for(
        ctx,
        w,
        x,
        m,
        y.dtype(),
        dequant_scratch.byte_len(),
        f32_gemm_scratch.numel(),
    ) {
        let p = open_pass(ctx, pass)?;
        dispatch_linear(ctx, p, w, x, y, m, dequant_scratch, f32_gemm_scratch)?;
        p.memory_barrier()
    } else {
        flush_pass(pass)?;
        dispatch_linear_host(w, x, y, m)
    }
}

pub(super) fn matvec_linear_rows(
    w: &LinearWeights,
    row_start: usize,
    rows: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let k = x.len();
    match w {
        LinearWeights::Affine(qw) => {
            let mut row_buf = vec![bf16::from_f32(0.0); k];
            for (r, slot) in out.iter_mut().take(rows).enumerate() {
                dequant_affine_row_into(qw, row_start + r, &mut row_buf)?;
                let mut acc = 0.0f32;
                for i in 0..k {
                    acc += row_buf[i].to_f32() * x[i];
                }
                *slot = acc;
            }
        }
        LinearWeights::Gguf(gw) => {
            let mut remaining = rows;
            let mut cur_start = row_start;
            let mut out_off = 0usize;
            for q in &gw.parts {
                if cur_start >= q.rows {
                    cur_start -= q.rows;
                    continue;
                }
                let take = remaining.min(q.rows - cur_start);
                let mut row_f = vec![0.0f32; k];
                for r in 0..take {
                    let start = (cur_start + r) * q.row_bytes;
                    gguf::dequantize(
                        q.ty,
                        &q.t.raw_bytes()[start..start + q.row_bytes],
                        &mut row_f,
                    )?;
                    let mut acc = 0.0f32;
                    for i in 0..k {
                        acc += row_f[i] * x[i];
                    }
                    out[out_off + r] = acc;
                }
                out_off += take;
                remaining -= take;
                cur_start = 0;
                if remaining == 0 {
                    break;
                }
            }
        }
    }
    Ok(())
}

pub(super) fn dequant_affine_row_into(
    qw: &QuantWeights,
    row: usize,
    dst: &mut [bf16],
) -> Result<()> {
    let k = qw.in_features();
    ensure!(dst.len() == k, "row buffer len {} != K {k}", dst.len());
    if qw.mode() == QuantMode::Mxfp8 {
        let groups = k / 32;
        let code_bytes = qw.codes.raw_bytes();
        let scale_bytes = qw.scales.raw_bytes();
        let c_row = &code_bytes[row * k..(row + 1) * k];
        let s_row = &scale_bytes[row * groups..(row + 1) * groups];
        for (i, d) in dst.iter_mut().enumerate() {
            let b = c_row[i];
            let s = match s_row[i / 32] {
                0 => f32::from_bits(0x0040_0000),
                255 => f32::NAN,
                e => f32::from_bits(u32::from(e) << 23),
            };
            let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = (b >> 3) & 0x0f;
            let man = f32::from(b & 0x07);
            let q = if exp == 15 && (b & 0x07) == 7 {
                f32::NAN
            } else if exp == 0 {
                sign * man * f32::from_bits((127 - 9) << 23)
            } else {
                sign * (1.0 + man / 8.0)
                    * f32::from_bits((127 + u32::from(exp) - 7) << 23)
            };
            *d = bf16::from_f32(q * s);
        }
        return Ok(());
    }
    let gs = qw.group_size;
    let groups = k / gs;
    let words = qw.codes.shape()[1];
    let codes: &[u32] = bytemuck::cast_slice(qw.codes.raw_bytes());
    let scales: &[bf16] = bytemuck::cast_slice(qw.scales.raw_bytes());
    let biases: &[bf16] = bytemuck::cast_slice(qw.biases.raw_bytes());
    let c_row = &codes[row * words..(row + 1) * words];
    let s_row = &scales[row * groups..(row + 1) * groups];
    let b_row = &biases[row * groups..(row + 1) * groups];
    let bits = qw.bits;
    let mask = (1u32 << bits) - 1;
    for (i, d) in dst.iter_mut().enumerate() {
        let g = i / gs;
        let bit_pos = i * bits;
        let w_idx = bit_pos >> 5;
        let bit_off = bit_pos & 31;
        let mut q = (c_row[w_idx] >> bit_off) & mask;
        if bit_off + bits > 32 {
            q |= (c_row[w_idx + 1] << (32 - bit_off)) & mask;
        }
        let w = s_row[g].to_f32() * (q as f32) + b_row[g].to_f32();
        *d = bf16::from_f32(w);
    }
    Ok(())
}

fn split_cols_host(src: &Tensor, dsts: &[&Tensor], m: usize) -> Result<()> {
    let total: usize = src.numel() / m;
    let raw: &[bf16] = bytemuck::cast_slice(src.raw_bytes());
    let mut col_off = 0usize;
    for d in dsts {
        let w = d.numel() / m;
        let mut out = vec![bf16::from_f32(0.0); m * w];
        for r in 0..m {
            out[r * w..(r + 1) * w]
                .copy_from_slice(&raw[r * total + col_off..r * total + col_off + w]);
        }
        d.write_bytes(bytemuck::cast_slice(&out))?;
        col_off += w;
    }
    Ok(())
}
