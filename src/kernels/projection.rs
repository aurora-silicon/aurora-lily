//! Planning for GGUF projections sharing an input. Select a reduction for
//! the workload before grouping weights and slicing rows so a verify tail
//! uses the same kernel family as decode.

use anyhow::{Result, ensure};

use super::glm53::{self, GemvLayout, GemvMode, QWeight};
use super::linear::{
    GpuCaps, ProjectionPlan, compatible_weight_key, plan_projection_rows,
};
#[cfg(target_os = "linux")]
use super::linear::{env_bool_not_false, env_flag_default_on};
use crate::metal::{ComputePass, MetalContext};
use crate::tensor::Tensor;

/// Whether the M5 16x16x16 `SINT8 x SINT8 -> SINT32` projection prefill path
/// is available on `ctx` and not disabled via `LILY_INT8_PREFILL=0` or
/// `LILY_PROJECTION_I8=0`.
pub(crate) fn projection_i8_available(ctx: &MetalContext) -> bool {
    #[cfg(target_os = "linux")]
    {
        ctx.matrix16_int8()
            && env_flag_default_on("LILY_INT8_PREFILL")
            && env_bool_not_false("LILY_PROJECTION_I8")
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = ctx;
        false
    }
}

/// BF16 conversion policy for the fallback path of
/// [`ProjectionRows::project_large_with_scratch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bf16FallbackPolicy {
    /// Convert `x` to BF16 only when `ctx.matrix_units()` holds: for a mixed
    /// `rest` slice only when some weight satisfies `glm53::gemm_bx_takes`,
    /// and unconditionally on all-fallback.
    MatrixUnitsGemmBx,
    /// Convert `x` to BF16 unconditionally on all-fallback, and for a mixed
    /// `rest` slice whenever some weight satisfies `glm53::gemm_bx_with_takes`
    /// (which also accepts `F16` and does not gate on `ctx.matrix_units()`).
    AlwaysGemmBxWith,
}

impl Bf16FallbackPolicy {
    fn needs_bf16_all(self, matrix_units: bool) -> bool {
        match self {
            Self::MatrixUnitsGemmBx => matrix_units,
            Self::AlwaysGemmBxWith => true,
        }
    }

    #[cfg(target_os = "linux")]
    fn needs_bf16_rest(self, matrix_units: bool, sets: &[(&QWeight, &Tensor)]) -> bool {
        match self {
            Self::MatrixUnitsGemmBx => {
                matrix_units && sets.iter().any(|(w, _)| glm53::gemm_bx_takes(w))
            }
            Self::AlwaysGemmBxWith => {
                sets.iter().any(|(w, _)| glm53::gemm_bx_with_takes(w))
            }
        }
    }
}

/// Bucket classification for mixed large-row INT8 projection splitting.
#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum I8Bucket {
    Q8,
    Kq,
    Other,
}

#[cfg(any(target_os = "linux", test))]
fn i8_bucket(ty: crate::gguf::GgmlType) -> I8Bucket {
    match ty {
        crate::gguf::GgmlType::Q8_0 => I8Bucket::Q8,
        crate::gguf::GgmlType::Q4K
        | crate::gguf::GgmlType::Q5K
        | crate::gguf::GgmlType::Q6K => I8Bucket::Kq,
        _ => I8Bucket::Other,
    }
}

/// Partitioned slices for a mixed large-row projection batch.
#[cfg(any(target_os = "linux", test))]
#[derive(Debug, PartialEq, Eq)]
struct I8Split<T> {
    q8: Vec<T>,
    kq: Vec<T>,
    rest: Vec<T>,
}

/// Splits `items` into `Q8_0`, K-quant (`Q4_K`/`Q5_K`/`Q6_K`), and other
/// buckets while preserving order within each bucket. Returns `None` unless an
/// INT8-eligible bucket shares the batch with at least one other distinct
/// bucket, since a single-bucket batch already failed whole-set selection.
#[cfg(any(target_os = "linux", test))]
fn split_i8_sets<T: Copy>(
    items: &[T],
    ty_of: impl Fn(T) -> crate::gguf::GgmlType,
) -> Option<I8Split<T>> {
    let (&first, rest) = items.split_first()?;
    let first = i8_bucket(ty_of(first));
    if rest.iter().all(|&item| i8_bucket(ty_of(item)) == first) {
        return None;
    }
    let (mut q8, mut kq, mut rest) = (Vec::new(), Vec::new(), Vec::new());
    for &item in items {
        match i8_bucket(ty_of(item)) {
            I8Bucket::Q8 => q8.push(item),
            I8Bucket::Kq => kq.push(item),
            I8Bucket::Other => rest.push(item),
        }
    }
    Some(I8Split { q8, kq, rest })
}

/// Appends rejected INT8 buckets into `split.rest` (`q8` before `kq`), keeping
/// each bucket's relative order.
#[cfg(any(target_os = "linux", test))]
fn merge_rejected_i8<T>(split: &mut I8Split<T>, q8_ok: bool, kq_ok: bool) {
    if !q8_ok {
        split.rest.append(&mut split.q8);
    }
    if !kq_ok {
        split.rest.append(&mut split.kq);
    }
}

/// Only a validated group can use a direct INT8 dispatch. The conversion
/// scratch is shared, so the caller orders writes between groups.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
enum I8Kernel {
    Q8,
    RepackedQ4,
    RawK,
}

#[cfg(target_os = "linux")]
impl I8Kernel {
    fn encode(
        self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        x: &Tensor,
        scratch: &Tensor,
        sets: &[(&QWeight, &Tensor)],
        len: usize,
    ) -> Result<()> {
        use super::embeddinggemma2::{
            dispatch_i8_q4_k_repacked_sets_f32, dispatch_i8_q8_0_sets_f32,
        };
        match self {
            Self::Q8 => dispatch_i8_q8_0_sets_f32(ctx, pass, x, scratch, sets, len)?,
            Self::RepackedQ4 => {
                dispatch_i8_q4_k_repacked_sets_f32(ctx, pass, x, scratch, sets, len)?
            }
            Self::RawK => glm53::dispatch_i8_kquant_raw_sets_f32(
                ctx, pass, x, scratch, sets, len,
            )?,
        }
        crate::lora::apply_lora_qweight_sets(ctx, pass, sets, x, len)
    }
}

/// Shared GGUF projection policy. Keep small rows on the exact GEMV
/// reduction even for a short prompt or several independent sessions.
#[derive(Clone, Copy)]
pub(crate) struct ProjectionRows {
    pub len: usize,
    pub gemv_limit: usize,
}

impl ProjectionRows {
    #[cfg(target_os = "linux")]
    fn i8_q8_0_eligible(
        self,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        scratch: &Tensor,
    ) -> bool {
        if self.len <= self.gemv_limit
            || self.len < 32
            || sets.is_empty()
            || x.dtype() != crate::tensor::DType::F32
        {
            return false;
        }
        let w0 = sets[0].0;
        let k = w0.cols;
        if w0.ty != crate::gguf::GgmlType::Q8_0 || !k.is_multiple_of(32) {
            return false;
        }
        if !matches!(
            w0.layout,
            glm53::QWeightLayout::RowMajor | glm53::QWeightLayout::Q8_0NaxTile16x32
        ) {
            return false;
        }
        if !sets.iter().all(|&(w, y)| {
            w.ty == crate::gguf::GgmlType::Q8_0
                && w.layout == w0.layout
                && w.cols == k
                && w.row_bytes == w0.row_bytes
                && y.dtype() == crate::tensor::DType::F32
        }) {
            return false;
        }
        if w0.layout == glm53::QWeightLayout::Q8_0NaxTile16x32
            && !sets.iter().all(|&(w, _)| glm53::repacked_q8_0_fits_u32(w))
        {
            return false;
        }
        super::embeddinggemma2::i8_scratch_bytes(self.len, k, false)
            .is_some_and(|need| scratch.byte_len() >= need)
    }

    /// Whether the M5 16x16x16 `SINT8 x SINT8 -> SINT32` direct Q8_0 prefill
    /// GEMM path can serve `sets` using `scratch` in place of BF16 `prepare`.
    #[cfg(target_os = "linux")]
    pub fn can_use_i8_q8_0(
        self,
        ctx: &MetalContext,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        scratch: &Tensor,
    ) -> bool {
        self.i8_q8_0_eligible(sets, x, scratch) && projection_i8_available(ctx)
    }

    #[cfg(target_os = "linux")]
    fn i8_q4_k_repacked_eligible(
        self,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        scratch: &Tensor,
    ) -> bool {
        if self.len <= self.gemv_limit
            || sets.is_empty()
            || x.dtype() != crate::tensor::DType::F32
        {
            return false;
        }
        let w0 = sets[0].0;
        let k = w0.cols;
        if w0.ty != crate::gguf::GgmlType::Q4K
            || k < 256
            || !k.is_multiple_of(256)
            || w0.layout != glm53::QWeightLayout::Q4KNaxTile16x32
        {
            return false;
        }
        if !sets.iter().all(|&(w, y)| {
            w.ty == crate::gguf::GgmlType::Q4K
                && w.layout == glm53::QWeightLayout::Q4KNaxTile16x32
                && w.cols == k
                && glm53::repacked_q4_k_fits_u32(w)
                && y.dtype() == crate::tensor::DType::F32
        }) {
            return false;
        }
        super::embeddinggemma2::i8_q4k_repacked_scratch_bytes(self.len, k)
            .is_some_and(|need| scratch.byte_len() >= need)
    }

    #[cfg(target_os = "linux")]
    fn i8_kquant_raw_eligible(
        self,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        scratch: &Tensor,
    ) -> bool {
        if self.len <= self.gemv_limit
            || self.len < 16
            || sets.is_empty()
            || x.dtype() != crate::tensor::DType::F32
            || !x.binding().1.is_multiple_of(4)
            || !scratch.binding().1.is_multiple_of(16)
        {
            return false;
        }
        let k = sets[0].0.cols;
        if k < 256 || !k.is_multiple_of(256) || x.numel() < self.len * k {
            return false;
        }
        let m16 = self.len.div_ceil(16);
        let k32 = k / 32;
        if m16
            .checked_mul(k32)
            .and_then(|v| v.checked_mul(32))
            .is_none_or(|v| v > i32::MAX as usize)
        {
            return false;
        }
        if !sets.iter().all(|&(w, y)| {
            glm53::i8_kquant_raw_takes(w)
                && w.cols == k
                && y.dtype() == crate::tensor::DType::F32
                && y.numel() >= self.len * w.rows
                && y.binding().1.is_multiple_of(4)
        }) {
            return false;
        }
        glm53::i8_kquant_scratch_bytes(self.len, k)
            .is_some_and(|need| scratch.byte_len() >= need)
    }

    /// Whether the M5 16x16x16 `SINT8 x SINT8 -> SINT32` raw K-quant
    /// (`Q4_K`, `Q5_K`, `Q6_K`, including mixed sets sharing one activation
    /// quantization) prefill GEMM path can serve `sets` using `scratch` in
    /// place of BF16 `prepare`.
    #[cfg(all(test, target_os = "linux"))]
    pub fn can_use_i8_kquant_raw(
        self,
        ctx: &MetalContext,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        scratch: &Tensor,
    ) -> bool {
        projection_i8_available(ctx) && self.i8_kquant_raw_eligible(sets, x, scratch)
    }

    /// The device and runtime switches have already admitted INT8. Select
    /// by weight layout and the actual input, output and scratch views.
    #[cfg(target_os = "linux")]
    fn i8_kernel(
        self,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        scratch: &Tensor,
    ) -> Option<I8Kernel> {
        match i8_bucket(sets.first()?.0.ty) {
            I8Bucket::Q8 if self.i8_q8_0_eligible(sets, x, scratch) => {
                Some(I8Kernel::Q8)
            }
            I8Bucket::Kq if self.i8_q4_k_repacked_eligible(sets, x, scratch) => {
                Some(I8Kernel::RepackedQ4)
            }
            I8Bucket::Kq if self.i8_kquant_raw_eligible(sets, x, scratch) => {
                Some(I8Kernel::RawK)
            }
            _ => None,
        }
    }

    /// Project a nonempty prompt group after the executor has handled its
    /// exact GEMV rows. Prefer one activation quantization. If the weights
    /// need different formats, reuse scratch in Q8, K-quant, BF16 order.
    /// The executor retains its own fallback kernels and output barriers.
    #[allow(clippy::too_many_arguments)]
    pub fn project_large_with_scratch(
        self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        scratch: &Tensor,
        x: &Tensor,
        sets: &[(&QWeight, &Tensor)],
        policy: Bf16FallbackPolicy,
        fallback: impl FnOnce(&[(&QWeight, &Tensor)], Option<&Tensor>) -> Result<()>,
    ) -> Result<()> {
        let convert = |cols| {
            glm53::to_bf16(ctx, pass, x, scratch, self.len * cols)?;
            pass.memory_barrier()?;
            Ok::<_, anyhow::Error>(scratch)
        };
        #[cfg(target_os = "linux")]
        if projection_i8_available(ctx) && x.dtype() == crate::tensor::DType::F32 {
            if let Some(kernel) = self.i8_kernel(sets, x, scratch) {
                return kernel.encode(ctx, pass, x, scratch, sets, self.len);
            }
            if let Some(mut split) = split_i8_sets(sets, |(w, _)| w.ty) {
                let q8 = self.i8_kernel(&split.q8, x, scratch);
                let kq = self.i8_kernel(&split.kq, x, scratch);
                if let Some(kernel) = q8 {
                    kernel.encode(ctx, pass, x, scratch, &split.q8, self.len)?;
                }
                if let Some(kernel) = kq {
                    if q8.is_some() {
                        pass.memory_barrier()?;
                    }
                    kernel.encode(ctx, pass, x, scratch, &split.kq, self.len)?;
                }
                if q8.is_some() || kq.is_some() {
                    merge_rejected_i8(&mut split, q8.is_some(), kq.is_some());
                    if split.rest.is_empty() {
                        return Ok(());
                    }
                    let xb = if policy.needs_bf16_rest(ctx.matrix_units(), &split.rest)
                    {
                        pass.memory_barrier()?;
                        Some(convert(split.rest[0].0.cols)?)
                    } else {
                        None
                    };
                    return fallback(&split.rest, xb);
                }
            }
        }
        // If every group missed, preserve the caller's original order.
        let xb = if policy.needs_bf16_all(ctx.matrix_units()) {
            Some(convert(sets[0].0.cols)?)
        } else {
            None
        };
        fallback(sets, xb)
    }

    /// Share one conversion across compatible weights. Short rows always
    /// use the executor's exact reduction and skip the INT8 capability query.
    pub fn project_with_scratch(
        self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        scratch: &Tensor,
        x: &Tensor,
        sets: &[(&QWeight, &Tensor)],
        mode: GemvMode,
    ) -> Result<()> {
        #[cfg(target_os = "linux")]
        if self.len > self.gemv_limit
            && projection_i8_available(ctx)
            && let Some(kernel) = self.i8_kernel(sets, x, scratch)
        {
            return kernel.encode(ctx, pass, x, scratch, sets, self.len);
        }
        let bf16 = self.prepare(ctx, pass, x, sets[0].0.cols, scratch)?;
        self.project(ctx, pass, sets, x, bf16, mode)
    }

    /// Prepare an input once for all projection groups reading it. On
    /// devices without matrix units the prompt kernels consume F32 directly.
    pub fn prepare<'a>(
        self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        input: &Tensor,
        width: usize,
        scratch: &'a Tensor,
    ) -> Result<Option<&'a Tensor>> {
        if self.len <= self.gemv_limit || !ctx.matrix_units() {
            return Ok(None);
        }
        glm53::to_bf16(ctx, pass, input, scratch, self.len * width)?;
        pass.memory_barrier()?;
        Ok(Some(scratch))
    }

    /// The graph can substitute a specialized GEMV before falling back
    /// here. Mixed weights use one dispatch per compatible group for short
    /// runs and share the prepared input for prompts. Leave the output
    /// barrier to the consumer so independent projections share one level.
    pub fn project(
        self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        bf16: Option<&Tensor>,
        mode: GemvMode,
    ) -> Result<()> {
        let plan = plan_projection_rows(
            self.len,
            self.gemv_limit,
            GpuCaps::from_ctx(ctx),
            false,
        );
        if plan == ProjectionPlan::Gemv {
            compatible_groups(sets, |group| {
                for chunk in group.chunks(4) {
                    mode.sets_chunked(ctx, pass, chunk, x, self.len)?;
                }
                Ok(())
            })?;
            return crate::lora::apply_lora_qweight_sets(ctx, pass, sets, x, self.len);
        }
        // For short prompt / continuation batches (`gemv_limit < len <= 16`)
        // on Linux matrix-unit GPUs, direct-load NAX cooperative-matrix kernels
        // (`cmat_q{4,5,6}_k_raw`, legacy `cmat_q4_k`, `cmat_q8_0_f32` for
        // `rows < 1024`, and BF16 `cmat_q8_0` for `rows >= 1024`; up to 4
        // compatible weights per dispatch) run 2-4x faster than `gemm_bx` or
        // `gemm`.
        if plan == ProjectionPlan::CmatShortPrompt {
            let mut cmat_sets: Vec<(glm53::CmatQuantPath, (&QWeight, &Tensor))> =
                Vec::new();
            let mut rest: Vec<(&QWeight, &Tensor)> = Vec::new();
            for &(w, y) in sets {
                if let Some(path) = glm53::cmat_quant_path(ctx, w, x, self.len) {
                    cmat_sets.push((path, (w, y)));
                } else {
                    rest.push((w, y));
                }
            }
            if !cmat_sets.is_empty() {
                for path in glm53::CmatQuantPath::ALL {
                    if !cmat_sets.iter().any(|(p, _)| *p == path) {
                        continue;
                    }
                    let path_sets: Vec<(&QWeight, &Tensor)> = cmat_sets
                        .iter()
                        .filter(|(p, _)| *p == path)
                        .map(|&(_, s)| s)
                        .collect();
                    compatible_groups(&path_sets, |group| {
                        for chunk in group.chunks(4) {
                            path.dispatch(ctx, pass, chunk, x, self.len)?;
                        }
                        Ok(())
                    })?;
                }
                for &(w, y) in &rest {
                    match bf16 {
                        Some(b) if glm53::gemm_bx_takes(w) && ctx.matrix_units() => {
                            glm53::gemm_bx(ctx, pass, w, b, y, self.len)?
                        }
                        _ => glm53::gemm(ctx, pass, w, x, y, self.len)?,
                    }
                }
                return crate::lora::apply_lora_qweight_sets(
                    ctx, pass, sets, x, self.len,
                );
            }
        }
        for &(w, y) in sets {
            match bf16 {
                Some(b) if glm53::gemm_bx_takes(w) && ctx.matrix_units() => {
                    glm53::gemm_bx(ctx, pass, w, b, y, self.len)?
                }
                _ => glm53::gemm(ctx, pass, w, x, y, self.len)?,
            }
        }
        crate::lora::apply_lora_qweight_sets(ctx, pass, sets, x, self.len)
    }
}

/// Gather non-adjacent weights that share a decoder and input layout.
/// The widest dispatch (Inkling BF16) binds eight outputs. The ordinary
/// GEMV takes four. Borrow homogeneous sets directly and preserve the
/// relative order of matching weights, including across a dispatch split.
pub(crate) fn compatible_groups(
    sets: &[(&QWeight, &Tensor)],
    mut dispatch: impl FnMut(&[(&QWeight, &Tensor)]) -> Result<()>,
) -> Result<()> {
    ensure!(!sets.is_empty(), "projection of 0 sets");
    let key = |w: &QWeight| compatible_weight_key(w.ty, w.layout, w.cols, w.row_bytes);
    for block in sets.chunks(8) {
        let first = key(block[0].0);
        if block[1..].iter().all(|(w, _)| key(w) == first) {
            dispatch(block)?;
            continue;
        }
        let mut used = [false; 8];
        for (i, &pair) in block.iter().enumerate() {
            if used[i] {
                continue;
            }
            let mut group = [pair; 8];
            let mut n = 1;
            for j in i + 1..block.len() {
                if key(block[j].0) == key(pair.0) {
                    used[j] = true;
                    group[n] = block[j];
                    n += 1;
                }
            }
            dispatch(&group[..n])?;
        }
    }
    Ok(())
}

/// Contiguous, disjoint slices, including a final partial chunk if needed.
pub(crate) fn row_chunks(
    m: usize,
    limit: usize,
) -> impl Iterator<Item = (usize, usize)> {
    (0..m).step_by(limit).map(move |off| (off, (m - off).min(limit)))
}

/// Projections using the ordinary f32-input GEMV, partitioned into compatible
/// homogeneous groups before chunking to <= 4 sets per dispatch.
pub(crate) fn gemv_sets_chunked(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
) -> Result<()> {
    compatible_groups(sets, |group| {
        GemvMode::Standard.sets_chunked(ctx, pass, group, x, m)
    })?;
    crate::lora::apply_lora_qweight_sets(ctx, pass, sets, x, m)
}

impl GemvMode {
    /// Keep the chosen reduction through the last short chunk, partitioning
    /// mixed-type/layout/width sets into compatible homogeneous groups first.
    pub(crate) fn sets_chunked(
        self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sets: &[(&QWeight, &Tensor)],
        x: &Tensor,
        m: usize,
    ) -> Result<()> {
        ensure!(!sets.is_empty(), "GEMV of 0 sets");
        compatible_groups(sets, |compat| {
            let min_limit = compat
                .iter()
                .map(|(w, _)| self.max_rows_for(ctx, w))
                .min()
                .unwrap_or(1);
            let max_limit = compat
                .iter()
                .map(|(w, _)| self.max_rows_for(ctx, w))
                .max()
                .unwrap_or(1);
            if m <= min_limit || min_limit == max_limit {
                for part in compat.chunks(4) {
                    gemv_chunks(part, x, m, min_limit, |group, xv, _, rows| {
                        self.sets(ctx, pass, group, xv, rows)
                    })?;
                }
                return Ok(());
            }
            // Mixed row limits at `m > min_limit` (e.g. a narrow fallback
            // weight grouped with a wide `cmat` weight at `m = 9..=16`):
            // partition so each weight keeps the exact same kernel and
            // precision as standalone.
            let mut narrow = Vec::new();
            let mut wide = Vec::new();
            for &(w, y) in compat {
                if self.max_rows_for(ctx, w) > min_limit {
                    wide.push((w, y));
                } else {
                    narrow.push((w, y));
                }
            }
            for part in wide.chunks(4) {
                gemv_chunks(part, x, m, max_limit, |group, xv, _, rows| {
                    self.sets(ctx, pass, group, xv, rows)
                })?;
            }
            for part in narrow.chunks(4) {
                gemv_chunks(part, x, m, min_limit, |group, xv, _, rows| {
                    self.sets(ctx, pass, group, xv, rows)
                })?;
            }
            Ok(())
        })
    }
}

/// Keep the original bindings on the common single-dispatch path. A chunk
/// advances each output by its own width, even when weights share an input.
/// The callback also receives the row offset for any auxiliary inputs.
pub(crate) fn gemv_chunks(
    sets: &[(&QWeight, &Tensor)],
    x: &Tensor,
    m: usize,
    limit: usize,
    mut dispatch: impl FnMut(&[(&QWeight, &Tensor)], &Tensor, usize, usize) -> Result<()>,
) -> Result<()> {
    if m <= limit {
        return dispatch(sets, x, 0, m);
    }
    let cols = sets[0].0.cols;
    for (off, rows) in row_chunks(m, limit) {
        let xv = x.view(off * cols, &[rows * cols])?;
        with_outputs(sets, off, rows, 0, |group| dispatch(group, &xv, off, rows))?;
    }
    Ok(())
}

/// Bind a slice of each output for a dispatch. A zero stride means packed
/// rows. Explicit strides leave any padding after the last row untouched.
pub(super) fn with_outputs(
    sets: &[(&QWeight, &Tensor)],
    off: usize,
    rows: usize,
    stride: usize,
    dispatch: impl FnOnce(&[(&QWeight, &Tensor)]) -> Result<()>,
) -> Result<()> {
    let view = |w: &QWeight, y: &Tensor| {
        let step = if stride == 0 { w.rows } else { stride };
        y.view(off * step, &[(rows - 1) * step + w.rows])
    };
    if let &[(w, y)] = sets {
        return dispatch(&[(w, &view(w, y)?)]);
    }
    let mut ys = Vec::with_capacity(sets.len());
    for &(w, y) in sets {
        ys.push(view(w, y)?);
    }
    let group: Vec<_> = sets.iter().zip(&ys).map(|((w, _), y)| (*w, y)).collect();
    dispatch(&group)
}

/// Grouped input projections can read several vectors from each strided row.
pub(crate) fn gemv_with_chunked(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    w: &QWeight,
    x: &Tensor,
    y: &Tensor,
    m: usize,
    l: GemvLayout,
) -> Result<()> {
    let limit = GemvMode::Standard.max_rows_for(ctx, w);
    if m <= limit {
        return glm53::gemv_with(ctx, pass, w, x, y, m, l);
    }
    let x_groups = w.rows.div_ceil(l.x_group);
    let y_stride = if l.y_row_stride == 0 { w.rows } else { l.y_row_stride };
    for (off, rows) in row_chunks(m, limit) {
        let xv = x.view(
            off * l.x_row_stride,
            &[(rows - 1) * l.x_row_stride + x_groups * w.cols],
        )?;
        let yv = y.view(off * y_stride, &[(rows - 1) * y_stride + w.rows])?;
        glm53::gemv_with(ctx, pass, w, &xv, &yv, rows, l)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/projection.rs"]
mod tests;
