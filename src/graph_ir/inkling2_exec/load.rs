//! Model loading, repack, validation, and initialization for
//! [`Inkling2GraphExec`].

use super::*;

/// When just short of full residency, put the deficit in the bucket
/// visited least often that can still keep at least seven eighths of its
/// experts. That caps extra LRU pressure in return for fewer decode waits.
/// Charge each slot at its own byte size, rounding the shortage up.
pub(super) fn pack_expert_slots(
    buckets: &[crate::experts::expert_store::GgufBucketSpec],
    experts: usize,
    schedule: &[(usize, usize, usize)],
    slots: &mut [usize],
) {
    let shortfall: u64 = buckets
        .iter()
        .zip(slots.iter())
        .map(|(b, &n)| (b.layers.len() * experts - n) as u64 * b.slice_bytes() as u64)
        .sum();
    if shortfall == 0 || buckets.len() < 2 {
        return;
    }
    let choice = buckets
        .iter()
        .enumerate()
        .filter_map(|(i, b)| {
            let missing = shortfall.div_ceil(b.slice_bytes() as u64) as usize;
            if b.layers.len() < 2 || missing > b.layers.len() * experts / 8 {
                return None;
            }
            let visits =
                schedule.iter().filter(|&&(_, p, _)| b.layers.contains(&p)).count();
            Some((visits, missing, i))
        })
        .min();
    if let Some((_, missing, i)) = choice {
        for (slot, b) in slots.iter_mut().zip(buckets) {
            *slot = b.layers.len() * experts;
        }
        slots[i] -= missing;
    }
}

fn view_f32(mapped: &Mapped, name: &str) -> Result<Tensor> {
    let (buf, at, info) = mapped.get(name)?;
    ensure!(info.ty == GgmlType::F32, "tensor {name} expected F32, got {:?}", info.ty);
    ensure!(at.is_multiple_of(4), "tensor {name} offset {at} not 4-byte aligned");
    let shape: Vec<usize> = info.dims.iter().rev().map(|&d| d as usize).collect();
    let whole = Tensor::from_buffer(buf.clone(), &[buf.length() / 4], DType::F32)?;
    whole.view(*at / 4, &shape)
}

fn copy_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let info = g.tensor(name).with_context(|| format!("missing tensor {name}"))?;
    let mut file = std::fs::File::open(&g.path)?;
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(info.offset))?;
    let mut raw = vec![0u8; info.bytes as usize];
    file.read_exact(&mut raw)?;
    let mut out = vec![0.0f32; info.row_len() * info.rows()];
    crate::gguf::dequantize(info.ty, &raw, &mut out)?;
    Ok(out)
}

/// Environment variable that turns lossless F32 -> BF16 controller repacking
/// off (`0`, `off`, `false`, `no`).
const REPACK_BF16_ENV: &str = "LILY_INKLING2_REPACK_BF16";

/// Whether the environment leaves lossless F32 -> BF16 controller repacking on.
/// Unset means on.
fn repack_bf16_env_enabled() -> bool {
    !std::env::var(REPACK_BF16_ENV).ok().as_deref().map(str::trim).is_some_and(|v| {
        ["0", "off", "false", "no"].iter().any(|off| v.eq_ignore_ascii_case(off))
    })
}

/// The tensor names of the four controllers (`q`, `k`, `v`, `ffn`) of a looped
/// layer as `(down, gain, forget)`, or `None` without a loop.
fn loop_ctrl_names(
    layout: LoopLayout,
) -> Option<[(&'static str, &'static str, &'static str); 4]> {
    match layout {
        LoopLayout::Mainline => Some([
            (
                "loop_q_ctrl_down.weight",
                "loop_q_ctrl_gain.weight",
                "loop_q_ctrl_forget.weight",
            ),
            (
                "loop_k_ctrl_down.weight",
                "loop_k_ctrl_gain.weight",
                "loop_k_ctrl_forget.weight",
            ),
            (
                "loop_v_ctrl_down.weight",
                "loop_v_ctrl_gain.weight",
                "loop_v_ctrl_forget.weight",
            ),
            (
                "loop_ffn_ctrl_down.weight",
                "loop_ffn_ctrl_gain.weight",
                "loop_ffn_ctrl_forget.weight",
            ),
        ]),
        LoopLayout::Unsloth => Some([
            (
                "loop_attn_down.weight",
                "loop_attn_gain.weight",
                "loop_attn_forget.weight",
            ),
            ("loop_k_down.weight", "loop_k_gain.weight", "loop_k_forget.weight"),
            ("loop_v_down.weight", "loop_v_gain.weight", "loop_v_forget.weight"),
            ("loop_mlp_down.weight", "loop_mlp_gain.weight", "loop_mlp_forget.weight"),
        ]),
        LoopLayout::None => None,
    }
}

/// The BF16 words of little-endian F32 words if every value survives the
/// conversion (low 16 bits of every word are zero).
fn f32_to_bf16_lossless(raw: &[u8]) -> Option<Vec<u8>> {
    if !raw.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    for word in raw.chunks_exact(4) {
        if word[0] != 0 || word[1] != 0 {
            return None;
        }
        out.extend_from_slice(&word[2..]);
    }
    Some(out)
}

/// BF16 copies of the loop controllers that passed the lossless check, by
/// tensor name, uploaded before the GGUF is mapped so that their F32 ranges
/// stay out of the mapping.
#[derive(Default)]
struct CtrlRepack {
    weights: HashMap<String, QWeight>,
    buffers: Vec<Buffer>,
    names: HashSet<String>,
    layers: HashSet<usize>,
    kept_layers: usize,
    saved_bytes: u64,
}

impl CtrlRepack {
    fn build(ctx: &MetalContext, g: &Gguf, cfg: &Config) -> Result<Self> {
        let mut out = Self::default();
        let Some(names) = loop_ctrl_names(cfg.loop_layout) else {
            return Ok(out);
        };
        if cfg.loop_count <= 1 {
            return Ok(out);
        }
        for i in cfg.loop_start..cfg.loop_end {
            let infos = names
                .iter()
                .flat_map(|&(d, gn, fg)| [d, gn, fg])
                .map(|s| g.require(&format!("blk.{i}.{s}")))
                .collect::<Result<Vec<&TensorInfo>>>()?;
            if !infos
                .iter()
                .all(|t| t.ty == GgmlType::F32 && t.row_len().is_multiple_of(8))
            {
                continue;
            }
            let mut packed = Vec::new();
            let mut spans = Vec::with_capacity(infos.len());
            for t in &infos {
                let raw = g.read_bytes(t.offset, usize::try_from(t.bytes)?)?;
                let Some(words) = f32_to_bf16_lossless(&raw) else {
                    break;
                };
                spans.push((packed.len() / 2, *t));
                packed.extend_from_slice(&words);
            }
            if spans.len() < infos.len() {
                out.kept_layers += 1;
                continue;
            }
            let all =
                Tensor::from_bytes(ctx, &packed, &[packed.len() / 2], DType::BF16)?;
            for (at, t) in spans {
                let view = all.view(at, &[t.rows(), t.row_len()])?;
                let w = QWeight::new(view, GgmlType::Bf16, t.row_len(), t.rows())?;
                ensure!(
                    w.t.binding().1.is_multiple_of(16),
                    "repacked {} is not 16-byte aligned",
                    t.name
                );
                out.saved_bytes += t.bytes / 2;
                out.names.insert(t.name.clone());
                out.weights.insert(t.name.clone(), w);
            }
            out.buffers.push(all.shared_buffer());
            out.layers.insert(i);
        }
        Ok(out)
    }

    fn contains(&self, name: &str) -> bool {
        self.names.contains(name)
    }

    fn layer(&self, i: usize) -> bool {
        self.layers.contains(&i)
    }

    fn take_buffers(&mut self) -> Vec<Buffer> {
        std::mem::take(&mut self.buffers)
    }

    fn take(&mut self, name: &str) -> Option<QWeight> {
        self.weights.remove(name)
    }

    /// Estimated GPU bytes saved when lossless F32 loop controllers are
    /// repacked to BF16 (`Self::build`). Used by the pre-load resident fit
    /// estimator without changing any runtime repack logic.
    fn estimate_saved_bytes(g: &Gguf, cfg: &Config) -> u64 {
        let Some(names) = loop_ctrl_names(cfg.loop_layout) else {
            return 0;
        };
        if cfg.loop_count <= 1 {
            return 0;
        }
        let mut saved = 0u64;
        for i in cfg.loop_start..cfg.loop_end {
            let mut layer_saved = 0u64;
            let mut all_f32 = true;
            for (down, gain, forget) in names {
                for suffix in [down, gain, forget] {
                    let name = format!("blk.{i}.{suffix}");
                    match g.tensor(&name) {
                        Some(t) if t.ty == GgmlType::F32 => layer_saved += t.bytes / 2,
                        _ => {
                            all_f32 = false;
                            break;
                        }
                    }
                }
                if !all_f32 {
                    break;
                }
            }
            if all_f32 {
                saved += layer_saved;
            }
        }
        saved
    }

    fn summary(&self) -> Option<String> {
        if self.names.is_empty() && self.kept_layers == 0 {
            return None;
        }
        let mut line = format!(
            "inkling2: repacked {} lossless F32 tensors to BF16 (-{:.1} MiB)",
            self.names.len(),
            self.saved_bytes as f64 / (1u64 << 20) as f64
        );
        if self.kept_layers > 0 {
            let noun =
                if self.kept_layers == 1 { "layer stays" } else { "layers stay" };
            line.push_str(&format!(
                "; {} looped {noun} F32 (not exactly BF16)",
                self.kept_layers
            ));
        }
        Some(line)
    }
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AneBudget {
    Load(Option<u64>),
    Skip,
}

#[cfg(target_os = "linux")]
struct LoadMemory {
    limit: u64,
    used: u64,
    recurrent: u64,
    checkpoints: u64,
    bytes_per_token: u64,
    streaming: Option<(u64, u64)>,
}

#[cfg(target_os = "linux")]
impl LoadMemory {
    const SCRATCH: u64 = 512 << 20;

    fn session(&self, tokens: u64) -> u64 {
        self.recurrent
            .saturating_mul(1 + self.checkpoints)
            .saturating_add(tokens.saturating_mul(self.bytes_per_token))
    }

    fn ane_budget(&self, auto: bool) -> AneBudget {
        let min_slab = self.streaming.map_or(0, |(_, slab)| slab);
        let spare = self.limit.saturating_sub(
            self.used
                .saturating_add(self.session(512))
                .saturating_add(Self::SCRATCH)
                .saturating_add(min_slab),
        );
        let budget = if self.streaming.is_some() {
            (spare / 3).min(1536 << 20)
        } else {
            (spare / 2).min(2048 << 20)
        };
        let Some((experts, _)) = self.streaming.filter(|_| auto) else {
            return AneBudget::Load(Some(budget));
        };
        let room = self.limit.saturating_sub(
            self.used.saturating_add(self.session(4096)).saturating_add(Self::SCRATCH),
        );
        let resident_floor = experts.saturating_mul(3).div_ceil(4);
        match room.checked_sub(resident_floor) {
            Some(above) if above > 0 => AneBudget::Load(Some(budget.min(above))),
            _ => AneBudget::Skip,
        }
    }
}

/// Quantizes a BF16 `[rows, cols]` row-major weight matrix into a compact
/// `GgmlType::Q4_0` GPU `QWeight` (18 bytes per 32 values) for speculative
/// drafting. Verification always runs against exact `output`.
fn quantize_bf16_to_q4_0(ctx: &MetalContext, w: &QWeight) -> Result<(QWeight, Buffer)> {
    ensure!(
        w.ty == GgmlType::Bf16,
        "quantize_bf16_to_q4_0 expects Bf16, got {:?}",
        w.ty
    );
    ensure!(w.cols.is_multiple_of(32), "Q4_0 cols {} not multiple of 32", w.cols);
    let src_len = w.rows * w.row_bytes;
    // SAFETY: `w.t` is host-visible unified/mapped memory and the GPU is idle during load.
    let src = unsafe { std::slice::from_raw_parts(w.t.contents_ptr(), src_len) };
    let src_row_bytes = w.row_bytes;
    let blocks_per_row = w.cols / 32;
    let out_row_bytes = blocks_per_row * 18;
    let mut out = vec![0u8; w.rows * out_row_bytes];
    out.par_chunks_exact_mut(out_row_bytes).enumerate().for_each(|(r, dst_row)| {
        let s_row = &src[r * src_row_bytes..(r + 1) * src_row_bytes];
        for b in 0..blocks_per_row {
            let mut vals = [0.0f32; 32];
            let mut max_abs = 0.0f32;
            let mut max_signed = 0.0f32;
            let base = b * 64;
            for j in 0..32 {
                let bits =
                    u16::from_le_bytes([s_row[base + 2 * j], s_row[base + 2 * j + 1]]);
                let v = bf16::from_bits(bits).to_f32();
                vals[j] = v;
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                    max_signed = v;
                }
            }
            // Match ggml quantize_row_q4_0_ref: d = max_signed / -8.0.
            let d = max_signed / -8.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let dst = &mut dst_row[b * 18..(b + 1) * 18];
            let d_bytes = f16::from_f32(d).to_le_bytes();
            dst[0] = d_bytes[0];
            dst[1] = d_bytes[1];
            for j in 0..16 {
                let lo = ((vals[j] * id + 8.5) as i32).clamp(0, 15) as u8;
                let hi = ((vals[j + 16] * id + 8.5) as i32).clamp(0, 15) as u8;
                dst[2 + j] = lo | (hi << 4);
            }
        }
    });
    let buf = ctx.new_buffer_with_bytes(&out)?;
    let t = Tensor::from_buffer(buf.clone(), &[out.len()], DType::I8)?;
    Ok((QWeight::new(t, GgmlType::Q4_0, w.cols, w.rows)?, buf))
}

/// Quantizes a BF16 `[rows, cols]` row-major weight matrix into
/// `GgmlType::Q8_0` (34 bytes per 32 values) for single-pass wide (`m=1..=8`)
/// DFlash2 / DSpark draft LM head projection. Verification always uses exact
/// `output`.
fn quantize_bf16_to_q8_0(ctx: &MetalContext, w: &QWeight) -> Result<(QWeight, Buffer)> {
    ensure!(
        w.ty == GgmlType::Bf16,
        "quantize_bf16_to_q8_0 expects Bf16, got {:?}",
        w.ty
    );
    ensure!(
        w.row_bytes == w.cols * 2,
        "quantize_bf16_to_q8_0 expects contiguous BF16 rows"
    );
    // SAFETY: `w.t` is host-visible unified/mapped memory and the GPU is idle during load.
    let src =
        unsafe { std::slice::from_raw_parts(w.t.contents_ptr(), w.rows * w.row_bytes) };
    let out = crate::dflash2::quantize_bf16_to_q8_0(src, w.rows, w.cols);
    let buf = ctx.new_buffer_with_bytes(&out)?;
    let t = Tensor::from_buffer(buf.clone(), &[out.len()], DType::I8)?;
    Ok((QWeight::new(t, GgmlType::Q8_0, w.cols, w.rows)?, buf))
}

/// Coalesced zero-copy read-only mmap window size for safetensors loading.
const ST_REGION_BYTES: u64 = 1 << 30;

/// Zero-copy read-only mmap view over selected tensors in a safetensors
/// [`Checkpoint`].
struct StMapped {
    tensors: HashMap<String, (Buffer, usize, usize)>,
    buffers: Vec<Buffer>,
}

impl StMapped {
    fn map_names(
        ctx: &MetalContext,
        ckpt: &Checkpoint,
        names: &[String],
    ) -> Result<Self> {
        let mut by_shard: HashMap<PathBuf, Vec<(String, u64, usize)>> = HashMap::new();
        for name in names {
            let meta = ckpt
                .meta(name)
                .with_context(|| format!("safetensors missing tensor {name}"))?;
            by_shard.entry(meta.shard().to_path_buf()).or_default().push((
                name.clone(),
                meta.start(),
                meta.byte_len(),
            ));
        }

        let mut tensors = HashMap::with_capacity(names.len());
        let mut buffers = Vec::new();
        for (shard, mut list) in by_shard {
            list.sort_by_key(|(_, start, _)| *start);
            let mut i = 0;
            while i < list.len() {
                let start = list[i].1;
                let mut end = start + list[i].2 as u64;
                let mut j = i + 1;
                while j < list.len()
                    && list[j].1 + list[j].2 as u64 - start <= ST_REGION_BYTES
                {
                    end = end.max(list[j].1 + list[j].2 as u64);
                    j += 1;
                }
                let (buf, inner) = ctx
                    .new_buffer_mapped(&shard, start, usize::try_from(end - start)?)
                    .with_context(|| {
                        format!(
                            "mapping {} bytes at {start} from {}",
                            end - start,
                            shard.display()
                        )
                    })?;
                for (name, t_start, t_len) in &list[i..j] {
                    let at = inner + usize::try_from(*t_start - start)?;
                    tensors.insert(name.clone(), (buf.clone(), at, *t_len));
                }
                buffers.push(buf);
                i = j;
            }
        }
        Ok(Self { tensors, buffers })
    }

    fn bf16_qweight(&self, name: &str, cols: usize, rows: usize) -> Result<QWeight> {
        let (buf, at, len) = self
            .tensors
            .get(name)
            .with_context(|| format!("unmapped safetensors tensor {name}"))?;
        let expected = rows * GgmlType::Bf16.row_bytes(cols)?;
        ensure!(
            *len == expected,
            "tensor {name} is {len} bytes, expected {expected} ({rows}x{cols} BF16)"
        );
        let whole = Tensor::from_buffer(buf.clone(), &[buf.length()], DType::I8)?;
        let view = whole.view(*at, &[*len])?;
        QWeight::new(view, GgmlType::Bf16, cols, rows)
    }

    fn f32_qweight(&self, name: &str, cols: usize, rows: usize) -> Result<QWeight> {
        let (buf, at, len) = self
            .tensors
            .get(name)
            .with_context(|| format!("unmapped safetensors tensor {name}"))?;
        let expected = rows * GgmlType::F32.row_bytes(cols)?;
        ensure!(
            *len == expected,
            "tensor {name} is {len} bytes, expected {expected} ({rows}x{cols} F32)"
        );
        let whole = Tensor::from_buffer(buf.clone(), &[buf.length()], DType::I8)?;
        let view = whole.view(*at, &[*len])?;
        QWeight::new(view, GgmlType::F32, cols, rows)
    }

    fn qweight_slice(
        &self,
        name: &str,
        ty: GgmlType,
        start_row: usize,
        rows: usize,
        cols: usize,
        total_rows: usize,
    ) -> Result<QWeight> {
        let (buf, at, len) = self
            .tensors
            .get(name)
            .with_context(|| format!("unmapped safetensors tensor {name}"))?;
        let row_bytes = ty.row_bytes(cols)?;
        let expected = total_rows * row_bytes;
        ensure!(
            *len == expected,
            "tensor {name} is {len} bytes, expected {expected} ({total_rows}x{cols} {ty:?})"
        );
        ensure!(
            start_row + rows <= total_rows,
            "tensor {name} slice {start_row}..{} exceeds {total_rows}",
            start_row + rows
        );
        let whole = Tensor::from_buffer(buf.clone(), &[buf.length()], DType::I8)?;
        let view = whole.view(*at + start_row * row_bytes, &[rows * row_bytes])?;
        QWeight::new(view, ty, cols, rows)
    }

    fn typed_tensor(
        &mut self,
        ctx: &MetalContext,
        ckpt: &Checkpoint,
        name: &str,
        dtype: DType,
        shape: &[usize],
        align: usize,
    ) -> Result<Tensor> {
        let elem = dtype.size();
        let expected_bytes = shape
            .iter()
            .product::<usize>()
            .checked_mul(elem)
            .with_context(|| format!("tensor {name} byte size overflow"))?;
        let (buf, at, len) = self
            .tensors
            .get(name)
            .with_context(|| format!("unmapped safetensors tensor {name}"))?;
        ensure!(
            *len == expected_bytes,
            "tensor {name} is {len} bytes, expected {expected_bytes} ({shape:?} {dtype:?})"
        );
        if at.is_multiple_of(align) {
            let total_elems = buf.length() / elem;
            let base = at / elem;
            if at.is_multiple_of(elem) && base + expected_bytes / elem <= total_elems {
                let whole = Tensor::from_buffer(buf.clone(), &[total_elems], dtype)?;
                return whole.view(base, shape);
            }
        }
        // Fallback when the safetensors header places the tensor at an unaligned offset.
        let raw = ckpt.read(name)?;
        ensure!(raw.len() == expected_bytes, "tensor {name} read len mismatch");
        let aligned_buf = ctx.new_buffer_with_bytes(&raw)?;
        self.buffers.push(aligned_buf.clone());
        Tensor::from_buffer(aligned_buf, shape, dtype)
    }

    fn bf16_or_f16_tensor(
        &mut self,
        ctx: &MetalContext,
        ckpt: &Checkpoint,
        name: &str,
        shape: &[usize],
    ) -> Result<Tensor> {
        let meta = ckpt
            .meta(name)
            .with_context(|| format!("safetensors missing tensor {name}"))?;
        ensure!(
            meta.shape == shape,
            "tensor {name} has shape {:?}, expected {shape:?}",
            meta.shape
        );
        match meta.dtype {
            SafetensorsDType::BF16 => {
                self.typed_tensor(ctx, ckpt, name, DType::BF16, shape, 2)
            }
            SafetensorsDType::F16 => {
                let mut raw = ckpt.read(name)?;
                f16_bytes_to_bf16_in_place(&mut raw);
                let buf = ctx.new_buffer_with_bytes(&raw)?;
                self.buffers.push(buf.clone());
                Tensor::from_buffer(buf, shape, DType::BF16)
            }
            ref other => {
                bail!("tensor {name} has dtype {other:?}, expected BF16 or F16")
            }
        }
    }

    fn mlx_quant_weights(
        &mut self,
        ctx: &MetalContext,
        ckpt: &Checkpoint,
        prefix: &str,
        cols: usize,
        rows: usize,
        spec: &QuantSpec,
    ) -> Result<QuantWeights> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scales");
        match spec.mode.as_str() {
            "affine" => {
                let b_name = format!("{prefix}.biases");
                ensure!(
                    cols.is_multiple_of(32) && cols.is_multiple_of(spec.group_size),
                    "{prefix}: cols={cols} incompatible with MLX affine bits={} gs={}",
                    spec.bits,
                    spec.group_size
                );
                let words = (cols / 32) * spec.bits;
                let groups = cols / spec.group_size;
                expect_meta(ckpt, &w_name, SafetensorsDType::U32, &[rows, words])?;
                let codes = self.typed_tensor(
                    ctx,
                    ckpt,
                    &w_name,
                    DType::U32,
                    &[rows, words],
                    4,
                )?;
                let scales =
                    self.bf16_or_f16_tensor(ctx, ckpt, &s_name, &[rows, groups])?;
                let biases =
                    self.bf16_or_f16_tensor(ctx, ckpt, &b_name, &[rows, groups])?;
                Ok(QuantWeights {
                    codes,
                    scales,
                    biases,
                    group_size: spec.group_size,
                    bits: spec.bits,
                    lora: None,
                })
            }
            "mxfp8" => {
                ensure!(
                    cols.is_multiple_of(32),
                    "{prefix}: cols={cols} not multiple of 32 for MXFP8"
                );
                let w_meta = ckpt
                    .meta(&w_name)
                    .with_context(|| format!("safetensors missing tensor {w_name}"))?;
                let codes = match w_meta.dtype {
                    SafetensorsDType::U32 => {
                        let words = cols / 4;
                        expect_meta(
                            ckpt,
                            &w_name,
                            SafetensorsDType::U32,
                            &[rows, words],
                        )?;
                        self.typed_tensor(
                            ctx,
                            ckpt,
                            &w_name,
                            DType::U32,
                            &[rows, words],
                            4,
                        )?
                    }
                    SafetensorsDType::F8E4M3 | SafetensorsDType::U8 => {
                        ensure!(
                            w_meta.shape == [rows, cols],
                            "tensor {w_name} has shape {:?}, expected [{rows}, {cols}]",
                            w_meta.shape
                        );
                        self.typed_tensor(
                            ctx,
                            ckpt,
                            &w_name,
                            DType::I8,
                            &[rows, cols],
                            4,
                        )?
                    }
                    ref other => {
                        bail!("unsupported MXFP8 weight dtype {other:?} for {w_name}")
                    }
                };
                let groups = cols / 32;
                expect_meta(ckpt, &s_name, SafetensorsDType::U8, &[rows, groups])?;
                let scales = self.typed_tensor(
                    ctx,
                    ckpt,
                    &s_name,
                    DType::I8,
                    &[rows, groups],
                    1,
                )?;
                let biases = codes.view(0, &[0])?;
                Ok(QuantWeights {
                    codes,
                    scales,
                    biases,
                    group_size: 32,
                    bits: 8,
                    lora: None,
                })
            }
            other => bail!(
                "{prefix}: unsupported dense MLX quantization mode {other:?} (dense nvfp4 is not yet supported by mlx_f32)"
            ),
        }
    }

    fn push_buffer(&mut self, buf: Buffer) {
        self.buffers.push(buf);
    }

    fn into_mapped(self) -> Mapped {
        Mapped::from_buffers(self.buffers)
    }
}

/// Reads an F32, BF16, or F16 tensor from `ckpt` into a `Vec<f32>`.
fn read_f32_vec(ckpt: &Checkpoint, name: &str) -> Result<Vec<f32>> {
    let meta = ckpt
        .meta(name)
        .with_context(|| format!("safetensors missing tensor {name}"))?;
    let raw = ckpt.read(name)?;
    match meta.dtype {
        SafetensorsDType::F32 => {
            ensure!(raw.len().is_multiple_of(4), "{name} byte len not multiple of 4");
            let mut out = Vec::with_capacity(raw.len() / 4);
            for &c in raw.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(c));
            }
            Ok(out)
        }
        SafetensorsDType::BF16 => {
            ensure!(raw.len().is_multiple_of(2), "{name} byte len not multiple of 2");
            let mut out = Vec::with_capacity(raw.len() / 2);
            for &c in raw.as_chunks::<2>().0 {
                out.push(bf16::from_le_bytes(c).to_f32());
            }
            Ok(out)
        }
        SafetensorsDType::F16 => {
            ensure!(raw.len().is_multiple_of(2), "{name} byte len not multiple of 2");
            let mut out = Vec::with_capacity(raw.len() / 2);
            for &c in raw.as_chunks::<2>().0 {
                out.push(f16::from_le_bytes(c).to_f32());
            }
            Ok(out)
        }
        ref other => bail!("tensor {name} has dtype {other:?}, expected F32/BF16/F16"),
    }
}

fn load_f32_gpu(
    ctx: &MetalContext,
    ckpt: &Checkpoint,
    name: &str,
    shape: &[usize],
) -> Result<Tensor> {
    let v = read_f32_vec(ckpt, name)?;
    let expected: usize = shape.iter().product();
    ensure!(
        v.len() == expected,
        "tensor {name} has {} elements, expected {expected} ({shape:?})",
        v.len()
    );
    Tensor::from_f32(ctx, &v, shape)
}

fn expect_meta<'a>(
    ckpt: &'a Checkpoint,
    name: &str,
    dtype: SafetensorsDType,
    shape: &[usize],
) -> Result<&'a TensorMeta> {
    let meta = ckpt
        .meta(name)
        .with_context(|| format!("safetensors missing tensor {name}"))?;
    ensure!(
        meta.dtype == dtype,
        "tensor {name} has dtype {:?}, expected {dtype:?}",
        meta.dtype
    );
    ensure!(
        meta.shape == shape,
        "tensor {name} has shape {:?}, expected {shape:?}",
        meta.shape
    );
    Ok(meta)
}

fn load_tm_expert_pair(
    ctx: &MetalContext,
    ckpt: &Checkpoint,
    prefix: &str,
    n_expert: usize,
    n_rows: usize,
    cols: usize,
    deinterleave_gu: bool,
) -> Result<(QWeight, Option<Tensor>, Buffer)> {
    let w_name = format!("{prefix}_weight");
    let s_name = format!("{prefix}_weight_scale");
    let meta = ckpt
        .meta(&w_name)
        .with_context(|| format!("safetensors missing expert tensor {w_name}"))?;

    match meta.dtype {
        SafetensorsDType::U8 => {
            expect_meta(
                ckpt,
                &w_name,
                SafetensorsDType::U8,
                &[n_expert, n_rows, cols / 2],
            )?;
            expect_meta(
                ckpt,
                &s_name,
                SafetensorsDType::F8E4M3,
                &[n_expert, n_rows, cols / 16],
            )?;
            let w_u8 = ckpt.read(&w_name)?;
            let s_fp8 = ckpt.read(&s_name)?;
            let packed = repack_nvfp4_experts(
                &w_u8,
                &s_fp8,
                n_expert,
                n_rows,
                cols,
                deinterleave_gu,
            )?;
            let buf = ctx.new_buffer_with_bytes(&packed)?;
            let t = Tensor::from_buffer(buf.clone(), &[packed.len()], DType::I8)?;
            let qw = QWeight::new(t, GgmlType::Nvfp4, cols, n_expert * n_rows)?;

            let amax_name = format!("{prefix}_weight_amax");
            let denom_name = format!("{prefix}_weight_outer_scale_denominator");
            let amax = read_f32_vec(ckpt, &amax_name)?;
            let denom = read_f32_vec(ckpt, &denom_name)?;
            let scales = compute_nvfp4_outer_scales(
                &amax,
                &denom,
                n_expert,
                &amax_name,
                &denom_name,
            )?;
            let scale_t = Tensor::from_f32(ctx, &scales, &[n_expert])?;
            Ok((qw, Some(scale_t), buf))
        }
        SafetensorsDType::F8E4M3 => {
            expect_meta(
                ckpt,
                &w_name,
                SafetensorsDType::F8E4M3,
                &[n_expert, n_rows, cols],
            )?;
            expect_meta(
                ckpt,
                &s_name,
                SafetensorsDType::U8,
                &[n_expert, n_rows, cols / 32],
            )?;
            let w_fp8 = ckpt.read(&w_name)?;
            let s_u8 = ckpt.read(&s_name)?;
            let packed = repack_mxfp8_to_q8_0_experts(
                &w_fp8,
                &s_u8,
                n_expert,
                n_rows,
                cols,
                deinterleave_gu,
            )?;
            let buf = ctx.new_buffer_with_bytes(&packed)?;
            let t = Tensor::from_buffer(buf.clone(), &[packed.len()], DType::I8)?;
            let qw = QWeight::new(t, GgmlType::Q8_0, cols, n_expert * n_rows)?;
            Ok((qw, None, buf))
        }
        ref other => bail!("unsupported expert dtype {other:?} for {w_name}"),
    }
}

/// Resolves the quantization descriptor for a dense or expert module prefix.
/// Returns `Ok(None)` when no `.scales` tensor exists (unquantized).
fn resolve_quant_spec(
    ckpt: &Checkpoint,
    qmap: &QuantMap,
    prefix: &str,
    rows: usize,
    cols: usize,
) -> Result<Option<QuantSpec>> {
    let s_name = format!("{prefix}.scales");
    let Some(s_meta) = ckpt.meta(&s_name) else {
        return Ok(None);
    };
    if let Some(spec) = qmap.for_module(prefix) {
        return Ok(Some(spec.clone()));
    }
    let w_name = format!("{prefix}.weight");
    let w_meta = ckpt.meta(&w_name).with_context(|| {
        format!("missing weight tensor {w_name} alongside {s_name}")
    })?;
    let s_last = *s_meta.shape.last().context("empty scales shape")?;
    let w_last = *w_meta.shape.last().context("empty weight shape")?;
    ensure!(
        s_last > 0 && cols.is_multiple_of(s_last),
        "{prefix}: cols={cols} not divisible by scales width {s_last}"
    );
    let gs = cols / s_last;
    match s_meta.dtype {
        SafetensorsDType::BF16 | SafetensorsDType::F16 => {
            ensure!(
                w_meta.dtype == SafetensorsDType::U32,
                "{prefix}: BF16/F16 scales expect U32 codes, got {:?}",
                w_meta.dtype
            );
            let bits = (w_last * 32) / cols;
            ensure!(
                matches!(bits, 2 | 3 | 4 | 5 | 6 | 8)
                    && matches!(gs, 32 | 64 | 128)
                    && w_last * 32 == cols * bits,
                "{prefix}: cannot infer affine quantization from shape {rows}x{cols} weight={:?} scales={:?}",
                w_meta.shape,
                s_meta.shape
            );
            Ok(Some(QuantSpec { bits, group_size: gs, mode: "affine".to_string() }))
        }
        SafetensorsDType::U8 | SafetensorsDType::F8E4M3 => match gs {
            16 => Ok(Some(QuantSpec {
                bits: 4,
                group_size: 16,
                mode: "nvfp4".to_string(),
            })),
            32 => Ok(Some(QuantSpec {
                bits: 8,
                group_size: 32,
                mode: "mxfp8".to_string(),
            })),
            _ => bail!("{prefix}: unsupported byte-scale group_size={gs}"),
        },
        ref other => bail!("{prefix}: unsupported scales dtype {other:?}"),
    }
}

fn push_dense_names(ckpt: &Checkpoint, prefix: &str, out: &mut Vec<String>) {
    out.push(format!("{prefix}.weight"));
    if ckpt.meta(&format!("{prefix}.scales")).is_some() {
        out.push(format!("{prefix}.scales"));
    }
    if ckpt.meta(&format!("{prefix}.biases")).is_some() {
        out.push(format!("{prefix}.biases"));
    }
}

fn load_omlx_dense(
    ctx: &MetalContext,
    ckpt: &Checkpoint,
    qmap: &QuantMap,
    st: &mut StMapped,
    prefix: &str,
    cols: usize,
    rows: usize,
) -> Result<QWeight> {
    if let Some(spec) = resolve_quant_spec(ckpt, qmap, prefix, rows, cols)? {
        let qw = st.mlx_quant_weights(ctx, ckpt, prefix, cols, rows, &spec)?;
        return QWeight::from_mlx(qw);
    }
    let w_name = format!("{prefix}.weight");
    let meta =
        ckpt.meta(&w_name).with_context(|| format!("missing tensor {w_name}"))?;
    match meta.dtype {
        SafetensorsDType::BF16 => st.bf16_qweight(&w_name, cols, rows),
        SafetensorsDType::F16 => {
            let t = st.bf16_or_f16_tensor(ctx, ckpt, &w_name, &[rows, cols])?;
            QWeight::new(t, GgmlType::Bf16, cols, rows)
        }
        SafetensorsDType::F32 => st.f32_qweight(&w_name, cols, rows),
        ref other => bail!("unsupported dense dtype {other:?} for {w_name}"),
    }
}

/// Zero-copy fused dense projection (`in_proj`, `q_proj`, `k_proj`, `v_proj`)
/// supporting row slicing without copying weight bytes.
enum DenseOrMlx {
    Mlx(QuantWeights),
    Plain { name: String, ty: GgmlType, total_rows: usize, cols: usize },
    OwnedBf16 { tensor: Tensor, total_rows: usize, cols: usize },
}

impl DenseOrMlx {
    fn open(
        ctx: &MetalContext,
        ckpt: &Checkpoint,
        qmap: &QuantMap,
        st: &mut StMapped,
        prefix: &str,
        cols: usize,
        total_rows: usize,
    ) -> Result<Self> {
        if let Some(spec) = resolve_quant_spec(ckpt, qmap, prefix, total_rows, cols)? {
            let qw =
                st.mlx_quant_weights(ctx, ckpt, prefix, cols, total_rows, &spec)?;
            return Ok(Self::Mlx(qw));
        }
        let name = format!("{prefix}.weight");
        let meta =
            ckpt.meta(&name).with_context(|| format!("missing tensor {name}"))?;
        match meta.dtype {
            SafetensorsDType::BF16 => {
                Ok(Self::Plain { name, ty: GgmlType::Bf16, total_rows, cols })
            }
            SafetensorsDType::F32 => {
                Ok(Self::Plain { name, ty: GgmlType::F32, total_rows, cols })
            }
            SafetensorsDType::F16 => {
                let tensor =
                    st.bf16_or_f16_tensor(ctx, ckpt, &name, &[total_rows, cols])?;
                Ok(Self::OwnedBf16 { tensor, total_rows, cols })
            }
            ref other => bail!("unsupported fused dense dtype {other:?} for {name}"),
        }
    }

    fn slice(&self, st: &StMapped, start_row: usize, rows: usize) -> Result<QWeight> {
        match self {
            Self::Mlx(qw) => QWeight::from_mlx(qw.view_rows(start_row, rows)?),
            Self::Plain { name, ty, total_rows, cols } => {
                st.qweight_slice(name, *ty, start_row, rows, *cols, *total_rows)
            }
            Self::OwnedBf16 { tensor, total_rows, cols } => {
                ensure!(
                    start_row + rows <= *total_rows,
                    "fused BF16 slice {start_row}..{} exceeds {total_rows}",
                    start_row + rows
                );
                let view = tensor.view(start_row * cols, &[rows, *cols])?;
                QWeight::new(view, GgmlType::Bf16, *cols, rows)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn load_omlx_expert_pair(
    ctx: &MetalContext,
    ckpt: &Checkpoint,
    qmap: &QuantMap,
    prefix: &str,
    n_expert: usize,
    n_rows: usize,
    cols: usize,
    deinterleave_gu: bool,
) -> Result<(QWeight, Option<Tensor>, Buffer)> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scales");
    let b_name = format!("{prefix}.biases");
    if let Some(spec) = resolve_quant_spec(ckpt, qmap, prefix, n_expert * n_rows, cols)?
    {
        match spec.mode.as_str() {
            "nvfp4" => {
                let w_meta = ckpt
                    .meta(&w_name)
                    .with_context(|| format!("missing expert tensor {w_name}"))?;
                match w_meta.dtype {
                    SafetensorsDType::U32 => {
                        expect_meta(
                            ckpt,
                            &w_name,
                            SafetensorsDType::U32,
                            &[n_expert, n_rows, cols / 8],
                        )?;
                    }
                    SafetensorsDType::U8 => {
                        expect_meta(
                            ckpt,
                            &w_name,
                            SafetensorsDType::U8,
                            &[n_expert, n_rows, cols / 2],
                        )?;
                    }
                    ref other => {
                        bail!("unsupported NVFP4 weight dtype {other:?} for {w_name}")
                    }
                }
                let s_meta = ckpt
                    .meta(&s_name)
                    .with_context(|| format!("missing expert scale {s_name}"))?;
                ensure!(
                    matches!(
                        s_meta.dtype,
                        SafetensorsDType::U8 | SafetensorsDType::F8E4M3
                    ),
                    "tensor {s_name} has dtype {:?}, expected U8/F8_E4M3",
                    s_meta.dtype
                );
                ensure!(
                    s_meta.shape == [n_expert, n_rows, cols / 16],
                    "tensor {s_name} has shape {:?}, expected [{n_expert}, {n_rows}, {}]",
                    s_meta.shape,
                    cols / 16
                );
                // oMLX sometimes emits an empty or zero-filled dummy `.biases` tensor on NVFP4.
                if ckpt.meta(&b_name).is_some() {
                    let b_raw = ckpt.read(&b_name)?;
                    ensure!(
                        b_raw.iter().all(|&b| b == 0),
                        "NVFP4 expert tensor {b_name} contains non-zero bias values"
                    );
                }
                let w_raw = ckpt.read(&w_name)?;
                let s_raw = ckpt.read(&s_name)?;
                let packed = repack_nvfp4_experts(
                    &w_raw,
                    &s_raw,
                    n_expert,
                    n_rows,
                    cols,
                    deinterleave_gu,
                )?;
                let buf = ctx.new_buffer_with_bytes(&packed)?;
                let t = Tensor::from_buffer(buf.clone(), &[packed.len()], DType::I8)?;
                let qw = QWeight::new(t, GgmlType::Nvfp4, cols, n_expert * n_rows)?;

                let gs_name = format!("{prefix}.global_scale");
                let denom_name = format!("{prefix}_weight_outer_scale_denominator");
                let scale_t = if ckpt.meta(&gs_name).is_some() {
                    let mut gs = read_f32_vec(ckpt, &gs_name)?;
                    if gs.len() == 1 {
                        gs = vec![gs[0]; n_expert];
                    }
                    let denom = if ckpt.meta(&denom_name).is_some() {
                        read_f32_vec(ckpt, &denom_name)?
                    } else {
                        vec![NVFP4_OUTER_SCALE_DENOM]
                    };
                    let scales = compute_nvfp4_outer_scales(
                        &gs,
                        &denom,
                        n_expert,
                        &gs_name,
                        &denom_name,
                    )?;
                    Some(Tensor::from_f32(ctx, &scales, &[n_expert])?)
                } else {
                    None
                };
                Ok((qw, scale_t, buf))
            }
            "affine" => {
                let words = (cols / 32) * spec.bits;
                let groups = cols / spec.group_size;
                expect_meta(
                    ckpt,
                    &w_name,
                    SafetensorsDType::U32,
                    &[n_expert, n_rows, words],
                )?;
                let sm = ckpt
                    .meta(&s_name)
                    .with_context(|| format!("missing expert scale {s_name}"))?;
                let bm = ckpt
                    .meta(&b_name)
                    .with_context(|| format!("missing expert bias {b_name}"))?;
                ensure!(
                    matches!(sm.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16)
                        && sm.shape == [n_expert, n_rows, groups],
                    "tensor {s_name} has dtype {:?} shape {:?}, expected BF16/F16 [{n_expert}, {n_rows}, {groups}]",
                    sm.dtype,
                    sm.shape
                );
                ensure!(
                    matches!(bm.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16)
                        && bm.shape == [n_expert, n_rows, groups],
                    "tensor {b_name} has dtype {:?} shape {:?}, expected BF16/F16 [{n_expert}, {n_rows}, {groups}]",
                    bm.dtype,
                    bm.shape
                );
                let w_raw = ckpt.read(&w_name)?;
                let mut s_raw = ckpt.read(&s_name)?;
                if sm.dtype == SafetensorsDType::F16 {
                    f16_bytes_to_bf16_in_place(&mut s_raw);
                }
                let mut b_raw = ckpt.read(&b_name)?;
                if bm.dtype == SafetensorsDType::F16 {
                    f16_bytes_to_bf16_in_place(&mut b_raw);
                }
                let packed = repack_mlx_affine_to_q8_0_experts(
                    &w_raw,
                    &s_raw,
                    &b_raw,
                    n_expert,
                    n_rows,
                    cols,
                    spec.bits,
                    spec.group_size,
                    deinterleave_gu,
                )?;
                let buf = ctx.new_buffer_with_bytes(&packed)?;
                let t = Tensor::from_buffer(buf.clone(), &[packed.len()], DType::I8)?;
                let qw = QWeight::new(t, GgmlType::Q8_0, cols, n_expert * n_rows)?;
                Ok((qw, None, buf))
            }
            "mxfp8" => {
                let w_meta = ckpt
                    .meta(&w_name)
                    .with_context(|| format!("missing expert tensor {w_name}"))?;
                match w_meta.dtype {
                    SafetensorsDType::U32 => {
                        expect_meta(
                            ckpt,
                            &w_name,
                            SafetensorsDType::U32,
                            &[n_expert, n_rows, cols / 4],
                        )?;
                    }
                    SafetensorsDType::F8E4M3 | SafetensorsDType::U8 => {
                        ensure!(
                            w_meta.shape == [n_expert, n_rows, cols],
                            "tensor {w_name} has shape {:?}, expected [{n_expert}, {n_rows}, {cols}]",
                            w_meta.shape
                        );
                    }
                    ref other => {
                        bail!("unsupported MXFP8 expert dtype {other:?} for {w_name}")
                    }
                }
                expect_meta(
                    ckpt,
                    &s_name,
                    SafetensorsDType::U8,
                    &[n_expert, n_rows, cols / 32],
                )?;
                let w_raw = ckpt.read(&w_name)?;
                let s_raw = ckpt.read(&s_name)?;
                let packed = repack_mxfp8_to_q8_0_experts(
                    &w_raw,
                    &s_raw,
                    n_expert,
                    n_rows,
                    cols,
                    deinterleave_gu,
                )?;
                let buf = ctx.new_buffer_with_bytes(&packed)?;
                let t = Tensor::from_buffer(buf.clone(), &[packed.len()], DType::I8)?;
                let qw = QWeight::new(t, GgmlType::Q8_0, cols, n_expert * n_rows)?;
                Ok((qw, None, buf))
            }
            other => {
                bail!("unsupported expert quantization mode {other:?} for {prefix}")
            }
        }
    } else {
        // Unquantized BF16/F16/F32 experts (de-interleave gate/up if needed).
        let meta = ckpt
            .meta(&w_name)
            .with_context(|| format!("missing expert tensor {w_name}"))?;
        let (ty, elem_bytes, is_f16) = match meta.dtype {
            SafetensorsDType::BF16 => (GgmlType::Bf16, 2usize, false),
            SafetensorsDType::F16 => (GgmlType::Bf16, 2usize, true),
            SafetensorsDType::F32 => (GgmlType::F32, 4usize, false),
            ref other => {
                bail!("unsupported unquantized expert dtype {other:?} for {w_name}")
            }
        };
        ensure!(
            meta.shape == [n_expert, n_rows, cols],
            "tensor {w_name} has shape {:?}, expected [{n_expert}, {n_rows}, {cols}]",
            meta.shape
        );
        let mut raw = ckpt.read(&w_name)?;
        if is_f16 {
            f16_bytes_to_bf16_in_place(&mut raw);
        }
        let row_bytes = cols * elem_bytes;
        let data = if deinterleave_gu {
            let mut out = vec![0u8; raw.len()];
            let half = n_rows / 2;
            for e in 0..n_expert {
                for out_r in 0..n_rows {
                    let src_r =
                        if out_r < half { 2 * out_r } else { 2 * (out_r - half) + 1 };
                    let s0 = (e * n_rows + src_r) * row_bytes;
                    let d0 = (e * n_rows + out_r) * row_bytes;
                    out[d0..d0 + row_bytes].copy_from_slice(&raw[s0..s0 + row_bytes]);
                }
            }
            out
        } else {
            raw
        };
        let buf = ctx.new_buffer_with_bytes(&data)?;
        let t = Tensor::from_buffer(buf.clone(), &[data.len()], DType::I8)?;
        let qw = QWeight::new(t, ty, cols, n_expert * n_rows)?;
        Ok((qw, None, buf))
    }
}

fn validate_spec_dims(spec: &ModelGraphSpec, cfg: &Config) -> Result<()> {
    ensure!(
        spec.arch_family == ARCH_LOOP || spec.arch_family == ARCH_PLAIN,
        "Inkling2GraphExec expected arch_family {ARCH_LOOP:?} or {ARCH_PLAIN:?}, got {:?}",
        spec.arch_family
    );
    ensure!(
        spec.dims.hidden_size == cfg.hidden,
        "spec hidden_size {} does not match checkpoint {}",
        spec.dims.hidden_size,
        cfg.hidden
    );
    ensure!(
        spec.dims.vocab_size == cfg.vocab_padded
            || spec.dims.vocab_size == cfg.vocab_unpadded,
        "spec vocab_size {} does not match checkpoint ({}/{})",
        spec.dims.vocab_size,
        cfg.vocab_unpadded,
        cfg.vocab_padded
    );
    ensure!(
        spec.dims.num_layers == cfg.n_phys || spec.dims.num_layers == cfg.n_visits,
        "spec num_layers {} does not match checkpoint (n_phys={}, n_visits={})",
        spec.dims.num_layers,
        cfg.n_phys,
        cfg.n_visits
    );
    Ok(())
}

/// Returns whether `name` identifies a routed MoE expert weight tensor that
/// can be excluded from the GPU mapping when SSD expert streaming is active.
fn is_routed_expert_tensor(name: &str) -> bool {
    name.ends_with(".ffn_gate_up_exps.weight")
        || name.ends_with(".ffn_down_exps.weight")
}

fn resolve_dflash2_dir(options: &LoadOptions) -> Result<Option<PathBuf>> {
    let dir = if options.mtp_drafts > 0 {
        options.dflash2.clone().or_else(crate::dflash2::dflash2_dir_from_env)
    } else {
        None
    };
    #[cfg(not(target_os = "linux"))]
    if dir.is_some() {
        bail!("--dflash2 / LILY_DFLASH2 is currently supported on Linux Vulkan only");
    }
    Ok(dir)
}

/// Discovers an `inkling2v` mmproj GGUF inside `model_path` (when it is a
/// checkpoint directory) or beside `model_path`.
fn find_vision_path(model_path: &Path, text_hidden: usize) -> Result<Option<PathBuf>> {
    if model_path.is_dir()
        && let Some(found) =
            find_vision_beside(&model_path.join("config.json"), text_hidden)?
    {
        return Ok(Some(found));
    }
    find_vision_beside(model_path, text_hidden)
}

/// Resolves the optional `inkling2v` vision `mmproj` path, rejecting
/// `--mmproj` paired with `--vision off` upfront.
fn resolve_mmproj_path(
    model_path: &Path,
    text_hidden: usize,
    options: &LoadOptions,
) -> Result<Option<PathBuf>> {
    ensure!(
        options.mmproj.is_none() || options.vision != VisionMode::Off,
        "--mmproj cannot be combined with --vision off"
    );
    if options.vision == VisionMode::Off {
        return Ok(None);
    }
    if let Some(mmproj) = &options.mmproj {
        Ok(Some(mmproj.clone()))
    } else {
        find_vision_path(model_path, text_hidden)
    }
}

/// Repacks unpacked oMLX F32 loop controllers (`4 x [down, gain, forget]`)
/// into a single lossless BF16 GPU buffer per layer when every word has zero
/// low 16 bits and the GPU lacks matrix units. Returns `Some(buffer)` and the
/// bytes saved when the layer was repacked.
fn pack_omlx_loop_core(
    ctx: &MetalContext,
    msg_query: Tensor,
    h: usize,
    rank: usize,
    down_raw: &[f32],
    gf_raw: &[f32],
    allow_repack: bool,
) -> Result<(LoopCoreW, Option<Buffer>, u64)> {
    let mut f32_mats: Vec<(Vec<f32>, usize, usize)> = Vec::with_capacity(12);
    for m in 0..4 {
        // `loop_down[m, half, i, r]` -> `[r, half * h + i]`.
        let mut down = vec![0.0f32; rank * 2 * h];
        for r in 0..rank {
            for half in 0..2 {
                for col in 0..h {
                    down[r * (2 * h) + half * h + col] =
                        down_raw[((m * 2 + half) * h + col) * rank + r];
                }
            }
        }
        // `loop_gain_forget[m, r, 0..h]` -> `gain[i, r]`, `[m, r, h..2*h]` -> `forget[i, r]`.
        let mut gain = vec![0.0f32; h * rank];
        let mut forget = vec![0.0f32; h * rank];
        for row in 0..h {
            for r in 0..rank {
                gain[row * rank + r] = gf_raw[(m * rank + r) * (2 * h) + row];
                forget[row * rank + r] = gf_raw[(m * rank + r) * (2 * h) + h + row];
            }
        }
        f32_mats.push((down, 2 * h, rank));
        f32_mats.push((gain, rank, h));
        f32_mats.push((forget, rank, h));
    }

    if allow_repack && (2 * h).is_multiple_of(8) && rank.is_multiple_of(8) {
        let mut packed = Vec::new();
        let mut spans = Vec::with_capacity(12);
        let mut lossless = true;
        for (vals, cols, rows) in &f32_mats {
            let Some(words) = f32_to_bf16_lossless(bytemuck::cast_slice(vals)) else {
                lossless = false;
                break;
            };
            spans.push((packed.len() / 2, *cols, *rows));
            packed.extend_from_slice(&words);
        }
        if lossless {
            let all =
                Tensor::from_bytes(ctx, &packed, &[packed.len() / 2], DType::BF16)?;
            let mut weights = Vec::with_capacity(12);
            for (at, cols, rows) in spans {
                let view = all.view(at, &[rows, cols])?;
                let w = QWeight::new(view, GgmlType::Bf16, cols, rows)?;
                ensure!(
                    w.t.binding().1.is_multiple_of(16),
                    "repacked oMLX loop controller is not 16-byte aligned"
                );
                weights.push(w);
            }
            let mut it = weights.into_iter();
            let mut take_ctrl = || -> Result<LoopCtrlW> {
                Ok(LoopCtrlW {
                    down: it.next().context("missing repacked down")?,
                    gain: it.next().context("missing repacked gain")?,
                    forget: it.next().context("missing repacked forget")?,
                })
            };
            let ctrl = [take_ctrl()?, take_ctrl()?, take_ctrl()?, take_ctrl()?];
            let saved = packed.len() as u64;
            return Ok((
                LoopCoreW { msg_query, ctrl, bf16_from_f32: true },
                Some(all.shared_buffer()),
                saved,
            ));
        }
    }

    let mut weights = Vec::with_capacity(12);
    for (vals, cols, rows) in &f32_mats {
        weights.push(QWeight::from_bytes(
            ctx,
            bytemuck::cast_slice(vals),
            GgmlType::F32,
            *cols,
            *rows,
        )?);
    }
    let mut it = weights.into_iter();
    let mut take_ctrl = || -> Result<LoopCtrlW> {
        Ok(LoopCtrlW {
            down: it.next().context("missing F32 down")?,
            gain: it.next().context("missing F32 gain")?,
            forget: it.next().context("missing F32 forget")?,
        })
    };
    let ctrl = [take_ctrl()?, take_ctrl()?, take_ctrl()?, take_ctrl()?];
    Ok((LoopCoreW { msg_query, ctrl, bf16_from_f32: false }, None, 0))
}

impl Inkling2GraphExec {
    /// Opens and zero-copy maps an Inkling 2 / Inkling 2 Loop GGUF with
    /// default [`LoadOptions`].
    #[allow(dead_code)]
    pub(crate) fn load_gguf(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        Self::load_gguf_with_options(ctx, gguf, spec, max_seq, &LoadOptions::default())
    }

    /// Opens and loads a native Inkling 2 Mini safetensors checkpoint
    /// directory (official Thinking Machines or oMLX/MLX layout) with default
    /// [`LoadOptions`].
    #[allow(dead_code)]
    pub(crate) fn load_dir(
        ctx: &MetalContext,
        dir: &Path,
        spec: &ModelGraphSpec,
        max_seq: usize,
    ) -> Result<Self> {
        Self::load_dir_with_options(ctx, dir, spec, max_seq, &LoadOptions::default())
    }

    /// Opens and loads a native Inkling 2 Mini safetensors checkpoint
    /// directory (official Thinking Machines `model.llm.*` or oMLX/MLX
    /// `model.*` layout), honoring [`LoadOptions`] (vision tower, memory
    /// limit, DFlash2/DSpark speculation, Linux ANE prefill, and lossless
    /// F32->BF16 controller repacking).
    pub(crate) fn load_dir_with_options(
        ctx: &MetalContext,
        dir: &Path,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        ensure!(
            options.lora.is_none(),
            "--lora is currently supported for GGUF Inkling 2 checkpoints (not safetensors Inkling 2 directories yet)"
        );
        ensure!(dir.is_dir(), "{} is not a directory", dir.display());
        let requested_kv = kv_format_from_env()?.unwrap_or(options.kv_format);
        let kv_format = resolve_kv_format(ctx, requested_kv)?;
        let cfg = Config::from_hf_dir(dir)?;
        validate_spec_dims(spec, &cfg)?;
        let mmproj_path = resolve_mmproj_path(dir, cfg.hidden, options)?;
        let ckpt = Checkpoint::open(dir)?;
        let checkpoints = options.session_checkpoints.unwrap_or(
            crate::engine::memory::CHECKPOINTS_PER_SESSION
                + crate::engine::memory::DECODE_CHECKPOINTS_PER_SESSION,
        );
        let effective_limit = options.memory_limit;
        let stop_ids = if spec.dims.eos_token_ids.is_empty() {
            vec![cfg.eos, cfg.pad]
        } else {
            spec.dims.eos_token_ids.clone()
        };
        let mut exec = if ckpt.meta("model.llm.embed.weight").is_some() {
            Self::load_dir_tm(
                ctx,
                cfg,
                ckpt,
                max_seq,
                stop_ids,
                effective_limit,
                kv_format,
            )?
        } else if ckpt.meta("model.embed.weight").is_some() {
            let qmap = QuantMap::from_hf_dir(dir)?;
            Self::load_dir_omlx(
                ctx,
                cfg,
                ckpt,
                &qmap,
                max_seq,
                stop_ids,
                effective_limit,
                kv_format,
            )?
        } else {
            bail!(
                "unrecognized Inkling-2 safetensors layout in {} (expected model.llm.embed.weight or model.embed.weight)",
                dir.display()
            )
        };
        let dflash2_dir = resolve_dflash2_dir(options)?;
        exec.finalize_load(
            ctx,
            dir,
            options,
            max_seq,
            checkpoints,
            None,
            None,
            dflash2_dir,
            mmproj_path,
        )?;
        Ok(exec)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_dir_omlx(
        ctx: &MetalContext,
        cfg: Config,
        ckpt: Checkpoint,
        qmap: &QuantMap,
        max_seq: usize,
        stop_ids: Vec<u32>,
        memory_limit: Option<u64>,
        kv_format: KvFormat,
    ) -> Result<Self> {
        let mut map_names = Vec::new();
        push_dense_names(&ckpt, "model.embed", &mut map_names);
        push_dense_names(&ckpt, "lm_head", &mut map_names);
        for i in 0..cfg.n_phys {
            let p = |s: &str| format!("model.layers.{i}.{s}");
            if cfg.swa[i] {
                push_dense_names(&ckpt, &p("attn.in_proj"), &mut map_names);
            } else {
                push_dense_names(&ckpt, &p("attn.q_proj"), &mut map_names);
                push_dense_names(&ckpt, &p("attn.k_proj"), &mut map_names);
                push_dense_names(&ckpt, &p("attn.v_proj"), &mut map_names);
            }
            push_dense_names(&ckpt, &p("attn.o_proj"), &mut map_names);
            if ckpt.meta(&p("mlp.router.weight")).is_some() {
                push_dense_names(&ckpt, &p("mlp.router"), &mut map_names);
            } else {
                map_names.push(p("mlp.router_weight"));
            }
        }
        let mut st = StMapped::map_names(ctx, &ckpt, &map_names)?;

        let h = cfg.hidden;
        let tok_embd = load_omlx_dense(
            ctx,
            &ckpt,
            qmap,
            &mut st,
            "model.embed",
            h,
            cfg.vocab_padded,
        )?;
        let tok_norm = load_f32_gpu(ctx, &ckpt, "model.embed_norm.weight", &[h])?;
        let output =
            load_omlx_dense(ctx, &ckpt, qmap, &mut st, "lm_head", h, cfg.vocab_padded)?;
        let output_norm = load_f32_gpu(ctx, &ckpt, "model.norm.weight", &[h])?;
        let output_res_query =
            load_f32_gpu(ctx, &ckpt, "model.final_input.query", &[h])?;

        let allow_repack = repack_bf16_env_enabled();
        let mut repacked_tensors = 0usize;
        let mut kept_layers = 0usize;
        let mut saved_bytes = 0u64;

        let mut layers = Vec::with_capacity(cfg.n_phys);
        for i in 0..cfg.n_phys {
            let p = |s: &str| format!("model.layers.{i}.{s}");
            let is_swa = cfg.swa[i];
            let (qw, kw) = (cfg.q_width(i), cfg.kv_width(i));
            let (nh, nkv, hd) = (cfg.n_head[i], cfg.n_head_kv[i], cfg.head_dim);
            let n_conv = cfg.sconv_l_cache;
            let extent = cfg.rel_extent_of(i);
            let rel_rows = nh * cfg.rel_len;

            // Transpose `attn.rel_proj` [rel_len, extent] -> [extent, rel_len] F32.
            let rel_raw = read_f32_vec(&ckpt, &p("attn.rel_proj"))?;
            ensure!(
                rel_raw.len() == cfg.rel_len * extent,
                "attn.rel_proj len {} != {}*{extent}",
                rel_raw.len(),
                cfg.rel_len
            );
            let mut rel_t = vec![0.0f32; extent * cfg.rel_len];
            for r in 0..cfg.rel_len {
                for e in 0..extent {
                    rel_t[e * cfg.rel_len + r] = rel_raw[r * extent + e];
                }
            }
            let attn_rel_bias = QWeight::from_bytes(
                ctx,
                bytemuck::cast_slice(&rel_t),
                GgmlType::F32,
                cfg.rel_len,
                extent,
            )?;

            // SWA k_conv/v_conv: [kw, n_conv] (no flip).
            // Global k_static/v_static: [n_conv, kw] -> flip(0).T -> [kw, n_conv].
            let (attn_k_conv, attn_v_conv) = if is_swa {
                (
                    load_f32_gpu(ctx, &ckpt, &p("attn.k_conv"), &[kw, n_conv])?,
                    load_f32_gpu(ctx, &ckpt, &p("attn.v_conv"), &[kw, n_conv])?,
                )
            } else {
                let flip_t = |name: &str| -> Result<Tensor> {
                    let raw = read_f32_vec(&ckpt, name)?;
                    ensure!(
                        raw.len() == n_conv * kw,
                        "{name} len {} != {n_conv}*{kw}",
                        raw.len()
                    );
                    let mut dst = vec![0.0f32; kw * n_conv];
                    for c in 0..kw {
                        for tap in 0..n_conv {
                            dst[c * n_conv + tap] = raw[(n_conv - 1 - tap) * kw + c];
                        }
                    }
                    Tensor::from_f32(ctx, &dst, &[kw, n_conv])
                };
                (flip_t(&p("attn.k_static"))?, flip_t(&p("attn.v_static"))?)
            };

            let (
                wq,
                wk,
                wv,
                attn_rel,
                attn_gate,
                attn_sink_proj,
                attn_k_conv_proj,
                attn_v_conv_proj,
            ) = if is_swa {
                let total = qw + kw + kw + rel_rows + qw + nh;
                let fused = DenseOrMlx::open(
                    ctx,
                    &ckpt,
                    qmap,
                    &mut st,
                    &p("attn.in_proj"),
                    h,
                    total,
                )?;
                let mut off = 0usize;
                let wq = fused.slice(&st, off, qw)?;
                off += qw;
                let wk = fused.slice(&st, off, kw)?;
                off += kw;
                let wv = fused.slice(&st, off, kw)?;
                off += kw;
                let attn_rel = fused.slice(&st, off, rel_rows)?;
                off += rel_rows;
                let attn_gate = fused.slice(&st, off, qw)?;
                off += qw;
                let attn_sink_proj = fused.slice(&st, off, nh)?;
                (wq, wk, wv, attn_rel, attn_gate, attn_sink_proj, None, None)
            } else {
                let q_total = qw + rel_rows + qw + nh;
                let kv_total = kw + n_conv * nkv;
                let q_fused = DenseOrMlx::open(
                    ctx,
                    &ckpt,
                    qmap,
                    &mut st,
                    &p("attn.q_proj"),
                    h,
                    q_total,
                )?;
                let k_fused = DenseOrMlx::open(
                    ctx,
                    &ckpt,
                    qmap,
                    &mut st,
                    &p("attn.k_proj"),
                    h,
                    kv_total,
                )?;
                let v_fused = DenseOrMlx::open(
                    ctx,
                    &ckpt,
                    qmap,
                    &mut st,
                    &p("attn.v_proj"),
                    h,
                    kv_total,
                )?;
                let mut off = 0usize;
                let wq = q_fused.slice(&st, off, qw)?;
                off += qw;
                let attn_rel = q_fused.slice(&st, off, rel_rows)?;
                off += rel_rows;
                let attn_gate = q_fused.slice(&st, off, qw)?;
                off += qw;
                let attn_sink_proj = q_fused.slice(&st, off, nh)?;
                let wk = k_fused.slice(&st, 0, kw)?;
                let kp = k_fused.slice(&st, kw, n_conv * nkv)?;
                let wv = v_fused.slice(&st, 0, kw)?;
                let vp = v_fused.slice(&st, kw, n_conv * nkv)?;
                (wq, wk, wv, attn_rel, attn_gate, attn_sink_proj, Some(kp), Some(vp))
            };
            let wo =
                load_omlx_dense(ctx, &ckpt, qmap, &mut st, &p("attn.o_proj"), qw, h)?;

            let loop_core =
                if cfg.loop_count > 1 && i >= cfg.loop_start && i < cfg.loop_end {
                    let msg_query =
                        load_f32_gpu(ctx, &ckpt, &p("loop_message.query"), &[4, h])?;
                    let rank = cfg.loop_gate_rank;
                    let down_raw = read_f32_vec(&ckpt, &p("loop_down"))?;
                    ensure!(
                        down_raw.len() == 4 * 2 * h * rank,
                        "loop_down len {} != {}",
                        down_raw.len(),
                        4 * 2 * h * rank
                    );
                    let gf_raw = read_f32_vec(&ckpt, &p("loop_gain_forget"))?;
                    ensure!(
                        gf_raw.len() == 4 * rank * 2 * h,
                        "loop_gain_forget len {} != {}",
                        gf_raw.len(),
                        4 * rank * 2 * h
                    );
                    let (lc, repack_buf, saved) = pack_omlx_loop_core(
                        ctx,
                        msg_query,
                        h,
                        rank,
                        &down_raw,
                        &gf_raw,
                        allow_repack,
                    )?;
                    if let Some(buf) = repack_buf {
                        st.push_buffer(buf);
                        repacked_tensors += 12;
                        saved_bytes += saved;
                    } else if allow_repack {
                        kept_layers += 1;
                    }
                    Some(lc)
                } else {
                    None
                };

            let (gate_up_exps, gate_up_scale, gate_up_buf) = load_omlx_expert_pair(
                ctx,
                &ckpt,
                qmap,
                &p("mlp.experts.w13"),
                cfg.n_expert,
                2 * cfg.ff_expert,
                h,
                true,
            )?;
            let (down_exps, down_scale, down_buf) = load_omlx_expert_pair(
                ctx,
                &ckpt,
                qmap,
                &p("mlp.experts.w2"),
                cfg.n_expert,
                h,
                cfg.ff_expert,
                false,
            )?;
            st.push_buffer(gate_up_buf);
            st.push_buffer(down_buf);

            let router = if ckpt.meta(&p("mlp.router.weight")).is_some() {
                load_omlx_dense(
                    ctx,
                    &ckpt,
                    qmap,
                    &mut st,
                    &p("mlp.router"),
                    h,
                    cfg.n_expert,
                )?
            } else {
                let rw_name = p("mlp.router_weight");
                let rw_meta = ckpt
                    .meta(&rw_name)
                    .with_context(|| format!("missing tensor {rw_name}"))?;
                match rw_meta.dtype {
                    SafetensorsDType::F32 => {
                        st.f32_qweight(&rw_name, h, cfg.n_expert)?
                    }
                    SafetensorsDType::BF16 => {
                        st.bf16_qweight(&rw_name, h, cfg.n_expert)?
                    }
                    SafetensorsDType::F16 => {
                        let t = st.bf16_or_f16_tensor(
                            ctx,
                            &ckpt,
                            &rw_name,
                            &[cfg.n_expert, h],
                        )?;
                        QWeight::new(t, GgmlType::Bf16, h, cfg.n_expert)?
                    }
                    ref other => {
                        bail!("unsupported router dtype {other:?} for {rw_name}")
                    }
                }
            };
            let exp_probs_b = if ckpt.meta(&p("mlp.router_bias")).is_some() {
                Some(load_f32_gpu(ctx, &ckpt, &p("mlp.router_bias"), &[cfg.n_expert])?)
            } else {
                None
            };

            let attn_res_query = if i > 0 {
                let shape: &[usize] = if is_swa { &[h] } else { &[3, h] };
                Some(load_f32_gpu(ctx, &ckpt, &p("attn_input.query"), shape)?)
            } else {
                None
            };

            layers.push(LayerW {
                is_swa,
                attn_norm: is_swa
                    .then(|| load_f32_gpu(ctx, &ckpt, &p("attn_norm.weight"), &[h]))
                    .transpose()?,
                attn_q_inp_norm: (!is_swa)
                    .then(|| load_f32_gpu(ctx, &ckpt, &p("q_input_norm.weight"), &[h]))
                    .transpose()?,
                attn_k_inp_norm: (!is_swa)
                    .then(|| load_f32_gpu(ctx, &ckpt, &p("k_input_norm.weight"), &[h]))
                    .transpose()?,
                attn_v_inp_norm: (!is_swa)
                    .then(|| load_f32_gpu(ctx, &ckpt, &p("v_input_norm.weight"), &[h]))
                    .transpose()?,
                wq,
                wk,
                wv,
                wo,
                attn_gate,
                attn_q_clip: load_f32_gpu(ctx, &ckpt, &p("attn.q_scale"), &[nh, hd])?,
                attn_sink_proj,
                attn_rel,
                attn_rel_bias,
                attn_rel_clip: load_f32_gpu(
                    ctx,
                    &ckpt,
                    &p("attn.r_scale"),
                    &[nh, cfg.rel_len],
                )?,
                attn_k_conv,
                attn_v_conv,
                attn_k_conv_proj,
                attn_v_conv_proj,
                attn_post_conv: load_f32_gpu(
                    ctx,
                    &ckpt,
                    &p("attn_conv"),
                    &[h, n_conv],
                )?,
                ffn_post_conv: load_f32_gpu(ctx, &ckpt, &p("mlp_conv"), &[h, n_conv])?,
                attn_res_query,
                ffn_res_query: load_f32_gpu(ctx, &ckpt, &p("mlp_input.query"), &[h])?,
                ffn_norm: load_f32_gpu(ctx, &ckpt, &p("mlp_norm.weight"), &[h])?,
                router,
                exp_probs_b,
                gate_up_exps,
                gate_up_scale,
                down_exps,
                down_scale,
                slot_of: None,
                n_slots: cfg.n_expert,
                loop_core,
            });
        }

        if repacked_tensors > 0 || kept_layers > 0 {
            let mut line = format!(
                "inkling2: repacked {repacked_tensors} lossless F32 tensors to BF16 (-{:.1} MiB)",
                saved_bytes as f64 / (1u64 << 20) as f64
            );
            if kept_layers > 0 {
                let noun = if kept_layers == 1 { "layer stays" } else { "layers stay" };
                line.push_str(&format!(
                    "; {kept_layers} looped {noun} F32 (not exactly BF16)"
                ));
            }
            eprintln!("{line}");
        }

        let schedule = cfg.schedule();
        let prefill_rows = if ctx.matrix_units() || ctx.matrix8_f16() {
            PREFILL_CHUNK
        } else {
            PREFILL_CHUNK_FALLBACK
        };
        let context_cap = max_seq.max(1).min(cfg.context_length).min(MAX_SEQ);
        Ok(Self {
            cfg,
            checkpoint_id: None,
            mapped: st.into_mapped(),
            stop_ids,
            tok_embd,
            tok_embd_paged: None,
            tok_norm,
            output,
            draft_output: None,
            output_norm,
            output_res_query,
            layers,
            schedule,
            prefill_rows,
            context_cap,
            memory_limit,
            fitted_context: None,
            acquire_reserve: None,
            dspark: None,
            dflash2: None,
            drafts: 0,
            vision: MultimodalTower::None,
            expert_cache: None,
            decode_delays: Vec::new(),
            #[cfg(target_os = "linux")]
            ane: None,
            kv_format,
        })
    }

    fn load_dir_tm(
        ctx: &MetalContext,
        cfg: Config,
        ckpt: Checkpoint,
        max_seq: usize,
        stop_ids: Vec<u32>,
        memory_limit: Option<u64>,
        kv_format: KvFormat,
    ) -> Result<Self> {
        let mut map_names = vec![
            "model.llm.embed.weight".to_string(),
            "model.llm.unembed.weight".to_string(),
        ];
        for i in 0..cfg.n_phys {
            let p = |s: &str| format!("model.llm.layers.{i}.{s}");
            map_names.extend([
                p("attn.wq_du.weight"),
                p("attn.wk_dv.weight"),
                p("attn.wv_dv.weight"),
                p("attn.wo_ud.weight"),
                p("attn.gate_attn.weight"),
                p("attn.attn_sink_proj.weight"),
                p("attn.wr_du.weight"),
                p("mlp.gate.weight"),
            ]);
            if !cfg.swa[i] {
                map_names.push(p("attn.k_sconv.weight_proj"));
                map_names.push(p("attn.v_sconv.weight_proj"));
            }
            if cfg.loop_count > 1 && i >= cfg.loop_start && i < cfg.loop_end {
                for c in ["attn", "k", "v", "mlp"] {
                    map_names.push(p(&format!("controllers.{c}.down_weight")));
                    map_names.push(p(&format!("controllers.{c}.gain_weight")));
                    map_names.push(p(&format!("controllers.{c}.forget_weight")));
                }
            }
        }
        let mut st = StMapped::map_names(ctx, &ckpt, &map_names)?;

        let h = cfg.hidden;
        let tok_embd =
            st.bf16_qweight("model.llm.embed.weight", h, cfg.vocab_padded)?;
        let tok_norm = load_f32_gpu(ctx, &ckpt, "model.llm.embed_norm.weight", &[h])?;
        let output =
            st.bf16_qweight("model.llm.unembed.weight", h, cfg.vocab_padded)?;
        let output_norm = load_f32_gpu(ctx, &ckpt, "model.llm.norm.weight", &[h])?;
        let output_res_query =
            load_f32_gpu(ctx, &ckpt, "model.llm.attn_res.output_query", &[h])?;

        let loop_queries = if cfg.loop_count > 1 {
            ensure!(
                cfg.loop_layout == LoopLayout::Unsloth,
                "expected Unsloth loop layout"
            );
            Some((
                read_f32_vec(&ckpt, "model.llm.middle_cycle_cross_pass_queries")?,
                read_f32_vec(&ckpt, "model.llm.middle_cycle_cross_pass_kv_queries")?,
            ))
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_phys);
        for i in 0..cfg.n_phys {
            let p = |s: &str| format!("model.llm.layers.{i}.{s}");
            let is_swa = cfg.swa[i];
            let (qw, kw) = (cfg.q_width(i), cfg.kv_width(i));
            let (nh, nkv, hd) = (cfg.n_head[i], cfg.n_head_kv[i], cfg.head_dim);
            let n_conv = cfg.sconv_l_cache;
            let extent = cfg.rel_extent_of(i);

            // Transpose `rel_logits_proj.proj` [rel_len, extent] -> [extent, rel_len] F32.
            let rel_raw = read_f32_vec(&ckpt, &p("attn.rel_logits_proj.proj"))?;
            ensure!(
                rel_raw.len() == cfg.rel_len * extent,
                "rel_logits_proj.proj len {} != {}*{}",
                rel_raw.len(),
                cfg.rel_len,
                extent
            );
            let mut rel_t = vec![0.0f32; extent * cfg.rel_len];
            for r in 0..cfg.rel_len {
                for e in 0..extent {
                    rel_t[e * cfg.rel_len + r] = rel_raw[r * extent + e];
                }
            }
            let attn_rel_bias = QWeight::from_bytes(
                ctx,
                bytemuck::cast_slice(&rel_t),
                GgmlType::F32,
                cfg.rel_len,
                extent,
            )?;

            // SWA k/v sconv: [kw, 1, n_conv] -> [kw, n_conv] (no flip).
            // Global k/v sconv static_w: [n_conv, kw] -> flip(0).T -> [kw, n_conv].
            let (attn_k_conv, attn_v_conv) = if is_swa {
                (
                    load_f32_gpu(ctx, &ckpt, &p("attn.k_sconv.weight"), &[kw, n_conv])?,
                    load_f32_gpu(ctx, &ckpt, &p("attn.v_sconv.weight"), &[kw, n_conv])?,
                )
            } else {
                let flip_t = |name: &str| -> Result<Tensor> {
                    let raw = read_f32_vec(&ckpt, name)?;
                    ensure!(
                        raw.len() == n_conv * kw,
                        "{name} len {} != {n_conv}*{kw}",
                        raw.len()
                    );
                    let mut dst = vec![0.0f32; kw * n_conv];
                    for c in 0..kw {
                        for tap in 0..n_conv {
                            dst[c * n_conv + tap] = raw[(n_conv - 1 - tap) * kw + c];
                        }
                    }
                    Tensor::from_f32(ctx, &dst, &[kw, n_conv])
                };
                (
                    flip_t(&p("attn.k_sconv.static_w"))?,
                    flip_t(&p("attn.v_sconv.static_w"))?,
                )
            };

            let loop_core =
                if cfg.loop_count > 1 && i >= cfg.loop_start && i < cfg.loop_end {
                    let (res_q, kv_q) = loop_queries
                        .as_ref()
                        .context("missing cross-pass loop queries")?;
                    let c = i - cfg.loop_start;
                    let mut packed = Vec::with_capacity(4 * h);
                    packed.extend_from_slice(&res_q[(2 * c) * h..(2 * c + 1) * h]);
                    packed.extend_from_slice(&kv_q[(2 * c) * h..(2 * c + 1) * h]);
                    packed.extend_from_slice(&kv_q[(2 * c + 1) * h..(2 * c + 2) * h]);
                    packed.extend_from_slice(&res_q[(2 * c + 1) * h..(2 * c + 2) * h]);
                    let msg_query = Tensor::from_f32(ctx, &packed, &[4, h])?;

                    let rank = cfg.loop_gate_rank;
                    let ctrl_names = ["attn", "k", "v", "mlp"];
                    let [c0, c1, c2, c3] = [0, 1, 2, 3].map(|m| {
                        let cn = ctrl_names[m];
                        Ok::<_, anyhow::Error>(LoopCtrlW {
                            down: st.bf16_qweight(
                                &p(&format!("controllers.{cn}.down_weight")),
                                2 * h,
                                rank,
                            )?,
                            gain: st.bf16_qweight(
                                &p(&format!("controllers.{cn}.gain_weight")),
                                rank,
                                h,
                            )?,
                            forget: st.bf16_qweight(
                                &p(&format!("controllers.{cn}.forget_weight")),
                                rank,
                                h,
                            )?,
                        })
                    });
                    Some(LoopCoreW {
                        msg_query,
                        ctrl: [c0?, c1?, c2?, c3?],
                        bf16_from_f32: false,
                    })
                } else {
                    None
                };

            let (gate_up_exps, gate_up_scale, gate_up_buf) = load_tm_expert_pair(
                ctx,
                &ckpt,
                &p("mlp.experts.w13"),
                cfg.n_expert,
                2 * cfg.ff_expert,
                h,
                true,
            )?;
            let (down_exps, down_scale, down_buf) = load_tm_expert_pair(
                ctx,
                &ckpt,
                &p("mlp.experts.w2"),
                cfg.n_expert,
                h,
                cfg.ff_expert,
                false,
            )?;
            st.push_buffer(gate_up_buf);
            st.push_buffer(down_buf);

            // `attn_res.attn_queries.{k}` is 1-offset: `k = i - 1` for `i >= 1`.
            let attn_res_query = if i > 0 {
                let qname = format!("model.llm.attn_res.attn_queries.{}", i - 1);
                let shape: &[usize] = if is_swa { &[h] } else { &[3, h] };
                Some(load_f32_gpu(ctx, &ckpt, &qname, shape)?)
            } else {
                None
            };

            layers.push(LayerW {
                is_swa,
                attn_norm: is_swa
                    .then(|| load_f32_gpu(ctx, &ckpt, &p("attn_norm.weight"), &[h]))
                    .transpose()?,
                attn_q_inp_norm: (!is_swa)
                    .then(|| load_f32_gpu(ctx, &ckpt, &p("q_input_norm.weight"), &[h]))
                    .transpose()?,
                attn_k_inp_norm: (!is_swa)
                    .then(|| load_f32_gpu(ctx, &ckpt, &p("k_input_norm.weight"), &[h]))
                    .transpose()?,
                attn_v_inp_norm: (!is_swa)
                    .then(|| load_f32_gpu(ctx, &ckpt, &p("v_input_norm.weight"), &[h]))
                    .transpose()?,
                wq: st.bf16_qweight(&p("attn.wq_du.weight"), h, qw)?,
                wk: st.bf16_qweight(&p("attn.wk_dv.weight"), h, kw)?,
                wv: st.bf16_qweight(&p("attn.wv_dv.weight"), h, kw)?,
                wo: st.bf16_qweight(&p("attn.wo_ud.weight"), qw, h)?,
                attn_gate: st.bf16_qweight(&p("attn.gate_attn.weight"), h, qw)?,
                attn_q_clip: load_f32_gpu(
                    ctx,
                    &ckpt,
                    &p("attn.q_l2_clip.scale"),
                    &[nh, hd],
                )?,
                attn_sink_proj: st.bf16_qweight(
                    &p("attn.attn_sink_proj.weight"),
                    h,
                    nh,
                )?,
                attn_rel: st.bf16_qweight(
                    &p("attn.wr_du.weight"),
                    h,
                    nh * cfg.rel_len,
                )?,
                attn_rel_bias,
                attn_rel_clip: load_f32_gpu(
                    ctx,
                    &ckpt,
                    &p("attn.rel_l2_clip.scale"),
                    &[nh, cfg.rel_len],
                )?,
                attn_k_conv,
                attn_v_conv,
                attn_k_conv_proj: (!is_swa)
                    .then(|| {
                        st.bf16_qweight(&p("attn.k_sconv.weight_proj"), h, n_conv * nkv)
                    })
                    .transpose()?,
                attn_v_conv_proj: (!is_swa)
                    .then(|| {
                        st.bf16_qweight(&p("attn.v_sconv.weight_proj"), h, n_conv * nkv)
                    })
                    .transpose()?,
                attn_post_conv: load_f32_gpu(
                    ctx,
                    &ckpt,
                    &p("attn_sconv.weight"),
                    &[h, n_conv],
                )?,
                ffn_post_conv: load_f32_gpu(
                    ctx,
                    &ckpt,
                    &p("mlp_sconv.weight"),
                    &[h, n_conv],
                )?,
                attn_res_query,
                ffn_res_query: load_f32_gpu(
                    ctx,
                    &ckpt,
                    &format!("model.llm.attn_res.mlp_queries.{i}"),
                    &[h],
                )?,
                ffn_norm: load_f32_gpu(ctx, &ckpt, &p("mlp_norm.weight"), &[h])?,
                router: st.bf16_qweight(&p("mlp.gate.weight"), h, cfg.n_expert)?,
                exp_probs_b: ckpt
                    .meta(&p("mlp.gate.bias"))
                    .is_some()
                    .then(|| {
                        load_f32_gpu(ctx, &ckpt, &p("mlp.gate.bias"), &[cfg.n_expert])
                    })
                    .transpose()?,
                gate_up_exps,
                gate_up_scale,
                down_exps,
                down_scale,
                slot_of: None,
                n_slots: cfg.n_expert,
                loop_core,
            });
        }

        let schedule = cfg.schedule();
        let prefill_rows = if ctx.matrix_units() || ctx.matrix8_f16() {
            PREFILL_CHUNK
        } else {
            PREFILL_CHUNK_FALLBACK
        };
        let context_cap = max_seq.max(1).min(cfg.context_length).min(MAX_SEQ);
        Ok(Self {
            cfg,
            checkpoint_id: None,
            mapped: st.into_mapped(),
            stop_ids,
            tok_embd,
            tok_embd_paged: None,
            tok_norm,
            output,
            draft_output: None,
            output_norm,
            output_res_query,
            layers,
            schedule,
            prefill_rows,
            context_cap,
            memory_limit,
            fitted_context: None,
            acquire_reserve: None,
            dspark: None,
            dflash2: None,
            drafts: 0,
            vision: MultimodalTower::None,
            expert_cache: None,
            decode_delays: Vec::new(),
            #[cfg(target_os = "linux")]
            ane: None,
            kv_format,
        })
    }

    /// Opens and zero-copy maps an Inkling 2 / Inkling 2 Loop GGUF across
    /// `Mainline`, `Unsloth`, and `None` loop layouts, honoring
    /// [`LoadOptions`] (vision tower, memory limit, SSD expert streaming,
    /// DFlash2/DSpark speculation, and Linux ANE prefill).
    pub(crate) fn load_gguf_with_options(
        ctx: &MetalContext,
        gguf: &Gguf,
        spec: &ModelGraphSpec,
        max_seq: usize,
        options: &LoadOptions,
    ) -> Result<Self> {
        let cfg = Config::from_gguf(gguf)?;
        schema::validate(gguf, &cfg)?;
        validate_spec_dims(spec, &cfg)?;

        let explicit_slots = plan::explicit_slots(options);
        let requested_kv = kv_format_from_env()?.unwrap_or(options.kv_format);
        let kv_format = resolve_kv_format(ctx, requested_kv)?;
        let checkpoints = options.session_checkpoints.unwrap_or(
            crate::engine::memory::CHECKPOINTS_PER_SESSION
                + crate::engine::memory::DECODE_CHECKPOINTS_PER_SESSION,
        );
        // Resolve optional external DFlash2 drafter and vision mmproj before
        // memory-limit derivation and resident-vs-streaming sizing so both
        // auto limits and `want_stream` account for companion files.
        let dflash2_dir = resolve_dflash2_dir(options)?;
        let mmproj_path = resolve_mmproj_path(&gguf.path, cfg.hidden, options)?;
        let effective_limit = plan::memory_limit(
            ctx,
            &gguf.path,
            options.memory_limit,
            mmproj_path.as_deref(),
        );
        if options.memory_limit.is_none()
            && let Some(limit) = effective_limit
        {
            eprintln!(
                "inkling2: auto memory limit {:.1} GiB ({:.1} GB) from available RAM / GPU working set",
                limit as f64 / (1u64 << 30) as f64,
                limit as f64 / 1e9,
            );
        }

        // Decide before mapping the GGUF whether routed experts should stream
        // from SSD via `ExpertCache` (2-tensor fused gate+up + down layout).
        let mut stream_store: Option<GgufExpertStore> = None;
        if (explicit_slots.is_some() || effective_limit.is_some()) && cfg.n_expert > 0 {
            let store = GgufExpertStore::open_fused_gate_up(
                gguf,
                cfg.n_phys,
                cfg.n_expert,
                cfg.ff_expert,
                cfg.hidden,
            )?;
            let want_stream = if explicit_slots.is_some() {
                true
            } else if let Some(limit) = effective_limit {
                let all_bytes: u64 = gguf.tensors.iter().map(|t| t.bytes).sum();
                let repack_savings = if repack_bf16_env_enabled() {
                    CtrlRepack::estimate_saved_bytes(gguf, &cfg)
                } else {
                    0
                };
                let paged_embed = paged_embed_enabled(ctx, effective_limit);
                let paged_embed_savings = if paged_embed {
                    gguf.tensor("token_embd.weight").map_or(0, |t| t.bytes)
                } else {
                    0
                };
                let vision_bytes = match mmproj_path.as_deref() {
                    Some(p) => std::fs::metadata(p)
                        .with_context(|| {
                            format!("reading mmproj metadata {}", p.display())
                        })?
                        .len(),
                    None => 0,
                };
                let df_cfg = dflash2_dir.as_deref().and_then(|dir| {
                    crate::dflash2::DFlash2Config::from_dir(dir, &cfg).ok()
                });
                let df_q8_cb = !ctx.matrix_units();
                let df_pack = crate::dflash2::resolve_dflash2_pack(df_q8_cb);
                let dflash2_weight_bytes = df_cfg.as_ref().map_or(0, |df| {
                    df.approx_weight_bytes_with_codebooks(df_pack, df_q8_cb)
                });
                let df_ring_bytes =
                    df_cfg.as_ref().and_then(|df| df.ring_bytes().ok()).unwrap_or(0);
                let dspark_path = if df_cfg.is_none() && options.mtp_drafts > 0 {
                    crate::inkling2::dspark::find_beside(&gguf.path, &cfg)?
                } else {
                    None
                };
                let dspark_weight_bytes = dspark_path
                    .as_deref()
                    .and_then(|p| std::fs::metadata(p).ok())
                    .map_or(0, |m| m.len());
                let has_drafter = df_cfg.is_some() || dspark_path.is_some();
                let draft_output_bytes = if options.mtp_drafts > 0
                    && has_drafter
                    && gguf
                        .tensor("output.weight")
                        .is_some_and(|t| t.ty == GgmlType::Bf16)
                {
                    (cfg.vocab_padded as u64) * ((cfg.hidden as u64) / 32 * 18)
                } else {
                    0
                };
                let all_rel_bias_f32 = (0..cfg.n_phys).all(|i| {
                    gguf.tensor(&format!("blk.{i}.attn_rel_bias.weight"))
                        .is_some_and(|t| t.ty == GgmlType::F32)
                });
                let has_rel_table =
                    needs_rel_table_for_ctx(ctx, &cfg, all_rel_bias_f32);
                let verify_drafts = if options.mtp_drafts > 0 && has_drafter {
                    options.mtp_drafts.min(crate::inkling2::dspark::MAX_DRAFTS)
                } else {
                    0
                };
                // Check resident feasibility at the narrowest practical
                // prefill width (64 rows, matching `select_prefill_rows_for_limit`
                // stepping down 256 -> 128 -> 64 -> 32) so models that fit
                // resident never stream experts unnecessarily.
                let min_prefill_rows = 64usize;
                let scratch_bytes = estimate_scratch_bytes(
                    &cfg,
                    min_prefill_rows,
                    has_rel_table,
                    paged_embed,
                    ctx.matrix_units(),
                    verify_drafts,
                    df_cfg.as_ref(),
                );
                let min_ctx = options
                    .session_context
                    .map_or(2048, |s| s.max_seq.clamp(512, 2048));
                let session_bytes = session_peak_for_cfg(
                    &cfg,
                    capacity_cap(min_ctx),
                    checkpoints,
                    kv_format,
                )
                .saturating_add(df_ring_bytes.saturating_mul(1 + checkpoints as u64));
                let est = ResidentEstimate {
                    total_gguf_bytes: all_bytes,
                    repack_savings,
                    paged_embed_savings,
                    vision_bytes,
                    drafter_weight_bytes: dflash2_weight_bytes
                        .saturating_add(dspark_weight_bytes),
                    draft_output_bytes,
                    scratch_bytes,
                    session_bytes,
                    safety_margin_bytes: RESIDENT_SAFETY_MARGIN,
                };
                est.should_stream(limit)
            } else {
                false
            };
            if want_stream {
                stream_store = Some(store);
            }
        }
        let skip_routed_experts = stream_store.is_some();
        let paged_embed = paged_embed_enabled(ctx, effective_limit);

        let generation = checkpoint::file_generation(&gguf.path)?;
        // Repacked controllers stay out of the mapping: their F32 ranges are
        // whole 9 MiB runs per layer, past the mapping's 1 MiB gap merge.
        let mut repacked = if repack_bf16_env_enabled() {
            CtrlRepack::build(ctx, gguf, &cfg)?
        } else {
            CtrlRepack::default()
        };
        let lora_set = options
            .lora
            .as_deref()
            .map(|d| crate::lora::LoraSet::load(ctx, d).map(std::rc::Rc::new))
            .transpose()?;
        let mut mapped = Mapped::map_only(ctx, gguf, |t| {
            !(skip_routed_experts && is_routed_expert_tensor(&t.name))
                && !(paged_embed && t.name == "token_embd.weight")
                && !repacked.contains(&t.name)
        })?
        .with_lora(lora_set.clone());
        // Pinned and counted with the weights they replace.
        mapped.buffers.extend(repacked.take_buffers());
        if let Some(line) = repacked.summary() {
            eprintln!("{line}");
        }

        let (tok_embd, tok_embd_paged) = if paged_embed {
            let info = gguf.require("token_embd.weight")?;
            let paged = crate::gguf::embed::PagedEmbed::open_typed(
                &gguf.path,
                info.offset,
                info.rows(),
                info.row_len(),
                info.ty,
            )?;
            eprintln!(
                "inkling2: paged token_embd.weight ({}, -{:.1} MiB GPU RAM)",
                info.ty.name(),
                info.bytes as f64 / (1u64 << 20) as f64,
            );
            let dummy = Tensor::zeros(ctx, &[1], DType::I8)?;
            let placeholder = QWeight {
                t: dummy,
                ty: info.ty,
                rows: info.rows(),
                cols: info.row_len(),
                row_bytes: info.row_bytes(),
                layout: QWeightLayout::RowMajor,
                mlx: None,
                lora: None,
            };
            (placeholder, Some(Arc::new(paged)))
        } else {
            (mapped.q("token_embd.weight")?, None)
        };
        let tok_norm = view_f32(&mapped, "token_embd_norm.weight")?;
        let output = mapped.q("output.weight")?;
        let output_norm = view_f32(&mapped, "output_norm.weight")?;
        let output_res_query = view_f32(&mapped, "output_res_query.weight")?;

        let unsloth_loop_q = if cfg.loop_layout == LoopLayout::Unsloth {
            Some((
                copy_f32(gguf, "loop_res_query.weight")?,
                copy_f32(gguf, "loop_kv_res_query.weight")?,
            ))
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_phys);
        for i in 0..cfg.n_phys {
            let n = |s: &str| format!("blk.{i}.{s}");
            let is_swa = cfg.swa[i];
            let loop_core = if cfg.loop_count > 1
                && i >= cfg.loop_start
                && i < cfg.loop_end
            {
                let names = loop_ctrl_names(cfg.loop_layout)
                    .context("looped layer without a loop layout")?;
                let msg_query = match cfg.loop_layout {
                    LoopLayout::Mainline => {
                        view_f32(&mapped, &n("loop_msg_query.weight"))?
                    }
                    LoopLayout::Unsloth => {
                        let (res_q, kv_q) = unsloth_loop_q
                            .as_ref()
                            .context("missing Unsloth loop query tensors")?;
                        let h = cfg.hidden;
                        let c = i - cfg.loop_start;
                        let mut packed = Vec::with_capacity(4 * h);
                        packed.extend_from_slice(&res_q[(2 * c) * h..(2 * c + 1) * h]);
                        packed.extend_from_slice(&kv_q[(2 * c) * h..(2 * c + 1) * h]);
                        packed
                            .extend_from_slice(&kv_q[(2 * c + 1) * h..(2 * c + 2) * h]);
                        packed.extend_from_slice(
                            &res_q[(2 * c + 1) * h..(2 * c + 2) * h],
                        );
                        Tensor::from_f32(ctx, &packed, &[4, h])?
                    }
                    LoopLayout::None => {
                        bail!("looped layer without a loop layout")
                    }
                };
                let mut weight = |s: &str| match repacked.take(&n(s)) {
                    Some(w) => Ok(w),
                    None => mapped.q(&n(s)),
                };
                let [c0, c1, c2, c3] = names.map(|(d, gn, fg)| {
                    Ok::<_, anyhow::Error>(LoopCtrlW {
                        down: weight(d)?,
                        gain: weight(gn)?,
                        forget: weight(fg)?,
                    })
                });
                Some(LoopCoreW {
                    msg_query,
                    ctrl: [c0?, c1?, c2?, c3?],
                    bf16_from_f32: repacked.layer(i),
                })
            } else {
                None
            };

            let (gate_up_exps, down_exps) = if skip_routed_experts {
                let gu_info = gguf.require(&n("ffn_gate_up_exps.weight"))?;
                let dn_info = gguf.require(&n("ffn_down_exps.weight"))?;
                let make_placeholder = |info: &TensorInfo| QWeight {
                    t: tok_embd.t.clone(),
                    ty: info.ty,
                    rows: info.rows(),
                    cols: info.row_len(),
                    row_bytes: info.row_bytes(),
                    layout: QWeightLayout::RowMajor,
                    mlx: None,
                    lora: None,
                };
                (make_placeholder(gu_info), make_placeholder(dn_info))
            } else {
                (
                    mapped.q(&n("ffn_gate_up_exps.weight"))?,
                    mapped.q(&n("ffn_down_exps.weight"))?,
                )
            };

            layers.push(LayerW {
                is_swa,
                attn_norm: is_swa
                    .then(|| view_f32(&mapped, &n("attn_norm.weight")))
                    .transpose()?,
                attn_q_inp_norm: (!is_swa)
                    .then(|| view_f32(&mapped, &n("attn_q_inp_norm.weight")))
                    .transpose()?,
                attn_k_inp_norm: (!is_swa)
                    .then(|| view_f32(&mapped, &n("attn_k_inp_norm.weight")))
                    .transpose()?,
                attn_v_inp_norm: (!is_swa)
                    .then(|| view_f32(&mapped, &n("attn_v_inp_norm.weight")))
                    .transpose()?,
                wq: mapped.q(&n("attn_q.weight"))?,
                wk: mapped.q(&n("attn_k.weight"))?,
                wv: mapped.q(&n("attn_v.weight"))?,
                wo: mapped.q(&n("attn_output.weight"))?,
                attn_gate: mapped.q(&n("attn_gate.weight"))?,
                attn_q_clip: view_f32(&mapped, &n("attn_q_clip.weight"))?,
                attn_sink_proj: mapped.q(&n("attn_sink_proj.weight"))?,
                attn_rel: mapped.q(&n("attn_rel.weight"))?,
                attn_rel_bias: mapped.q(&n("attn_rel_bias.weight"))?,
                attn_rel_clip: view_f32(&mapped, &n("attn_rel_clip.weight"))?,
                attn_k_conv: view_f32(&mapped, &n("attn_k_conv.weight"))?,
                attn_v_conv: view_f32(&mapped, &n("attn_v_conv.weight"))?,
                attn_k_conv_proj: (!is_swa)
                    .then(|| mapped.q(&n("attn_k_conv_proj.weight")))
                    .transpose()?,
                attn_v_conv_proj: (!is_swa)
                    .then(|| mapped.q(&n("attn_v_conv_proj.weight")))
                    .transpose()?,
                attn_post_conv: view_f32(&mapped, &n("attn_post_conv.weight"))?,
                ffn_post_conv: view_f32(&mapped, &n("ffn_post_conv.weight"))?,
                attn_res_query: (i > 0)
                    .then(|| view_f32(&mapped, &n("attn_res_query.weight")))
                    .transpose()?,
                ffn_res_query: view_f32(&mapped, &n("ffn_res_query.weight"))?,
                ffn_norm: view_f32(&mapped, &n("ffn_norm.weight"))?,
                router: mapped.q(&n("ffn_gate_inp.weight"))?,
                exp_probs_b: gguf
                    .tensor(&n("exp_probs_b.bias"))
                    .is_some()
                    .then(|| view_f32(&mapped, &n("exp_probs_b.bias")))
                    .transpose()?,
                gate_up_exps,
                gate_up_scale: gguf
                    .tensor(&n("ffn_gate_up_exps.scale"))
                    .is_some()
                    .then(|| view_f32(&mapped, &n("ffn_gate_up_exps.scale")))
                    .transpose()?,
                down_exps,
                down_scale: gguf
                    .tensor(&n("ffn_down_exps.scale"))
                    .is_some()
                    .then(|| view_f32(&mapped, &n("ffn_down_exps.scale")))
                    .transpose()?,
                slot_of: None,
                n_slots: cfg.n_expert,
                loop_core,
            });
        }

        let schedule = cfg.schedule();
        let checkpoint_id = checkpoint::checkpoint_identity(gguf, &generation)?;
        #[cfg(target_os = "linux")]
        let checkpoint_id =
            format!("{checkpoint_id}-mu{}-m8{}", ctx.matrix_units(), ctx.matrix8_f16());
        let checkpoint_id = if let Some(ref lora) = lora_set {
            lora.finish()?;
            mapped.buffers.extend(lora.buffers());
            format!("{checkpoint_id};lora={}", lora.identity())
        } else {
            checkpoint_id
        };
        let default_prefill = if ctx.matrix_units() || ctx.matrix8_f16() {
            PREFILL_CHUNK
        } else {
            PREFILL_CHUNK_FALLBACK
        };
        let prefill_rows = if ctx.matrix_units() {
            default_prefill
        } else {
            plan::prefill_rows_for_limit(default_prefill, effective_limit)
        };
        let context_cap = max_seq.max(1).min(cfg.context_length).min(MAX_SEQ);
        let stop_ids = tokenizer::stop_ids(gguf).unwrap_or_else(|_| {
            if spec.dims.eos_token_ids.is_empty() {
                vec![cfg.eos, cfg.pad]
            } else {
                spec.dims.eos_token_ids.clone()
            }
        });

        let mut exec = Self {
            cfg,
            checkpoint_id: Some(checkpoint_id),
            mapped,
            stop_ids,
            tok_embd,
            tok_embd_paged,
            tok_norm,
            output,
            draft_output: None,
            output_norm,
            output_res_query,
            layers,
            schedule,
            prefill_rows,
            context_cap,
            memory_limit: effective_limit,
            fitted_context: None,
            acquire_reserve: None,
            dspark: None,
            dflash2: None,
            drafts: 0,
            vision: MultimodalTower::None,
            expert_cache: None,
            decode_delays: Vec::new(),
            #[cfg(target_os = "linux")]
            ane: None,
            kv_format,
        };
        exec.finalize_load(
            ctx,
            &gguf.path,
            options,
            max_seq,
            checkpoints,
            stream_store,
            explicit_slots,
            dflash2_dir,
            mmproj_path,
        )?;
        Ok(exec)
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_load(
        &mut self,
        ctx: &MetalContext,
        model_path: &Path,
        options: &LoadOptions,
        max_seq: usize,
        checkpoints: usize,
        stream_store: Option<GgufExpertStore>,
        explicit_slots: Option<usize>,
        dflash2_dir: Option<PathBuf>,
        mmproj_path: Option<PathBuf>,
    ) -> Result<()> {
        if !ctx.matrix_units() {
            self.prefill_rows =
                plan::prefill_rows_for_limit(self.prefill_rows, self.memory_limit);
        }
        // Optional external DFlash2 parallel block-diffusion drafter (`--dflash2`
        // / `LILY_DFLASH2`), plus optional hybrid DSpark fallback.
        if let Some(df_dir) = &dflash2_dir {
            let q8_codebooks = self.memory_limit.is_some() && !ctx.matrix_units();
            let pack = crate::dflash2::resolve_dflash2_pack(q8_codebooks);
            // The rings on disk hold what these weights and this config made.
            let drafter = checkpoint::dir_generation(df_dir).ok();
            let mut df = crate::dflash2::DFlash2Weights::load_with_codebooks(
                ctx,
                df_dir,
                &self.cfg,
                pack,
                q8_codebooks,
            )?;
            let load_hybrid_dspark = self.memory_limit.is_none()
                && std::env::var("LILY_DFLASH2_HYBRID").is_ok_and(|v| v == "1");
            if load_hybrid_dspark
                && let Some(dp) =
                    crate::inkling2::dspark::find_beside(model_path, &self.cfg)?
            {
                let d = Inkling2Dspark::load(ctx, &dp, &self.cfg)?;
                eprintln!(
                    "inkling2 dspark: {} ({:.2} GB, hybrid fallback)",
                    dp.display(),
                    d.bytes as f64 / 1e9
                );
                df.hybrid_path = Some(dp);
                self.dspark = Some(d);
            }
            let hybrid_note = if self.dspark.is_some() {
                ", hybrid DSpark fallback enabled"
            } else {
                ""
            };
            eprintln!(
                "inkling2 dflash2: loaded {} layers (block_size={}, window={}, {}, {:.1} MiB{hybrid_note}) from {}",
                df.config.num_hidden_layers,
                df.config.block_size,
                df.config.sliding_window,
                pack.label(),
                df.bytes as f64 / (1024.0 * 1024.0),
                df_dir.display(),
            );
            self.drafts = options.mtp_drafts.clamp(
                1,
                df.config.max_drafts().min(crate::inkling2::dspark::MAX_DRAFTS),
            );
            // The state here does not grow a `full_attention` layer's ring with
            // the context, so there would be rows missing on disk.
            let drafter = drafter.filter(|_| !df.config.has_full_attention());
            self.checkpoint_id =
                self.checkpoint_id.take().zip(drafter).map(|(id, d)| {
                    format!("{id};dflash2={d}-{}-{q8_codebooks}", pack.label())
                });
            self.dflash2 = Some(Box::new(df));
            if self.output.ty == GgmlType::Bf16 && self.output.mlx.is_none() {
                self.draft_output = Some(if self.memory_limit.is_none() {
                    quantize_bf16_to_q8_0(ctx, &self.output)?
                } else {
                    quantize_bf16_to_q4_0(ctx, &self.output)?
                });
            }
        } else if options.mtp_drafts > 0
            && let Some(dp) =
                crate::inkling2::dspark::find_beside(model_path, &self.cfg)?
        {
            let d = Inkling2Dspark::load(ctx, &dp, &self.cfg)?;
            eprintln!(
                "inkling2 dspark: {} ({:.2} GB)",
                dp.display(),
                d.bytes as f64 / 1e9
            );
            self.drafts = options.mtp_drafts.min(crate::inkling2::dspark::MAX_DRAFTS);
            self.dspark = Some(d);
            if self.output.ty == GgmlType::Bf16 && self.output.mlx.is_none() {
                self.draft_output = Some(if self.memory_limit.is_none() {
                    quantize_bf16_to_q8_0(ctx, &self.output)?
                } else {
                    quantize_bf16_to_q4_0(ctx, &self.output)?
                });
            }
        }

        if let Some(d) = self.dspark.as_mut() {
            let head = self.draft_output.as_ref().map_or(&self.output, |(q, _)| q);
            match d.measure_batched_unembed(ctx, head)? {
                Some(0) => eprintln!(
                    "inkling2 dspark: unembedding the draft slots one at a time: a GEMV of \
                     several rows of the {} draft head rounds differently on this GPU, or \
                     the measurement could not run",
                    head.ty.name()
                ),
                Some(n) => eprintln!(
                    "inkling2 dspark: unembedding the draft slots in GEMVs of up to {n} rows \
                     of the {} draft head",
                    head.ty.name()
                ),
                None => {}
            }
        }

        // Optional `inkling2v` vision tower resolved before `want_stream`.
        if let Some(vp) = mmproj_path {
            let v = Inkling2Vision::load(ctx, &vp, self.cfg.hidden)?;
            let ane = v.ane_non_vulkan_bytes();
            let ane_note = if ane > 0 {
                format!(", {:.2} GB ANE outside Vulkan", ane as f64 / 1e9)
            } else {
                String::new()
            };
            eprintln!(
                "inkling2 vision: {} ({} blocks, {:.2} GB{ane_note})",
                vp.display(),
                v.cfg.n_layer,
                v.bytes as f64 / 1e9
            );
            self.vision = MultimodalTower::Inkling2 { vision: Box::new(v) };
        }

        // Load optional ANE prefill projections for the 24 physical layers
        // (reused across all 48 visits), respecting `LILY_ANE_PREFILL` and
        // `memory_limit`.
        #[cfg(target_os = "linux")]
        let ane_auto = std::env::var("LILY_ANE_PREFILL").is_err();
        #[cfg(target_os = "linux")]
        {
            let budget = self.memory_limit.map_or(AneBudget::Load(None), |limit| {
                LoadMemory {
                    limit,
                    used: (ctx.current_allocated() + self.ane_non_vulkan_bytes())
                        as u64,
                    recurrent: self.recurrent_bytes() as u64,
                    checkpoints: checkpoints as u64,
                    bytes_per_token: self.bytes_per_token() as u64,
                    streaming: stream_store
                        .as_ref()
                        .map(|s| (s.total_expert_bytes(), s.min_slab_bytes())),
                }
                .ane_budget(ane_auto)
            });
            match budget {
                AneBudget::Skip => eprintln!(
                    "inkling2 ane: skipped: under SSD expert streaming it would leave \
                     fewer than 75% of the routed experts resident; set \
                     LILY_ANE_PREFILL to force"
                ),
                AneBudget::Load(max_ane_bytes) => {
                    let ane_layers: Vec<Inkling2AneLayerWeights<'_>> = self
                        .layers
                        .iter()
                        .map(|lw| Inkling2AneLayerWeights {
                            wq: &lw.wq,
                            attn_gate: &lw.attn_gate,
                            wo: &lw.wo,
                        })
                        .collect();
                    self.ane = match Inkling2AnePrefill::maybe_load_weights(
                        ctx,
                        &self.cfg,
                        &ane_layers,
                        max_ane_bytes,
                    ) {
                        Ok(a) => a,
                        Err(e) => {
                            eprintln!(
                                "inkling2 ane: initialization failed ({e:#}); falling back to GPU prefill"
                            );
                            None
                        }
                    };
                }
            }
        }

        if let Some(store) = stream_store {
            let resident =
                (ctx.current_allocated() + self.ane_non_vulkan_bytes()) as u64;
            let slab = SlabPlan {
                explicit_slots,
                limit: self.memory_limit,
                resident,
                full_rows: self.prefill_rows,
                max_seq: options.session_context.map(|s| s.max_seq),
            };
            let mut slots = slab.slots(
                &store,
                self,
                |m, rows| {
                    plan::scratch_bytes(ctx, ctx.current_allocated(), || {
                        Inkling2GraphBatchScratch::new_with_rows(ctx, m, rows)
                    })
                },
                |m, tokens| m.session_peak(capacity_cap(tokens), checkpoints) as u64,
            )?;
            if explicit_slots.is_none()
                && self.prefill_rows >= self.schedule.len()
                && std::env::var_os("LILY_EXPERT_TRACE").is_none()
            {
                pack_expert_slots(
                    store.buckets(),
                    store.experts(),
                    &self.schedule,
                    &mut slots,
                );
            }
            let cache = ExpertCacheBuilder::from_options(model_path, options)
                .build_fused(
                    ctx,
                    store,
                    self.memory_limit,
                    self.cfg.n_expert_used,
                    &slots,
                    "inkling2",
                )?;
            self.attach_expert_cache(cache)?;
        }

        // Fit prompt chunk size and max context under `memory_limit`,
        // accounting for both Vulkan allocations and non-Vulkan ANE kernel RAM.
        if let Some(limit) = self.memory_limit {
            let start_rows = self.prefill_rows;
            let (rows, allocated, ctx_len) = fit_with_ane_fallback(
                self,
                "inkling2 ane",
                |m| {
                    let before = ctx.current_allocated();
                    let resident = (before + m.ane_non_vulkan_bytes()) as u64;
                    select_prefill_rows_for_limit(
                        start_rows,
                        limit,
                        |rows| {
                            let scratch = plan::scratch_bytes(ctx, before, || {
                                Inkling2GraphBatchScratch::new_with_rows(ctx, m, rows)
                            })?;
                            Ok(resident + scratch)
                        },
                        |allocated| m.fit_context(limit, allocated, checkpoints),
                    )
                },
                |m, _| {
                    let mut dropped = false;
                    #[cfg(target_os = "linux")]
                    if ane_auto && m.ane.is_some() {
                        m.ane = None;
                        dropped = true;
                    }
                    if m.vision.drop_auto_ane() {
                        dropped = true;
                    }
                    dropped
                },
            )?;
            self.prefill_rows = rows;
            self.fitted_context = Some(ctx_len);
            self.context_cap = max_seq.max(1).min(ctx_len).min(MAX_SEQ);
            self.acquire_reserve =
                Some(self.session_peak(capacity_cap(ctx_len), checkpoints) as u64);
            let ane = self.ane_non_vulkan_bytes();
            let ane_note = if ane > 0 {
                format!(" (including {:.2} GB ANE outside Vulkan)", ane as f64 / 1e9)
            } else {
                String::new()
            };
            let reserve = self.acquire_reserve.unwrap_or(0);
            let kv_label = self.kv_format_name();
            eprintln!(
                "inkling2: --memory-limit-gb {:.1} ({:.2} GB) leaves {:.2} GB \
                 after {:.2} GB weights+scratch{ane_note}: up to {ctx_len} tokens \
                 ({checkpoints} snapshots, {kv_label} K/V, {:.2} GB a session at \
                 its largest), prompt runs of {rows} rows",
                limit as f64 / (1u64 << 30) as f64,
                limit as f64 / 1e9,
                limit.saturating_sub(allocated) as f64 / 1e9,
                allocated as f64 / 1e9,
                reserve as f64 / 1e9,
            );
        }

        Ok(())
    }
}
