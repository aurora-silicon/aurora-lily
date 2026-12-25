//! Multiple FP16 projections share one ANE submission and one completion
//! fence. All inputs change ownership together, including on partial chunks.

use super::*;
use crate::ane::AneDeviceInfo;
use crate::ane_hwx::{Fp16Projection, compile_fp16_projections};

struct Surface {
    gpu: Buffer,
    channels: usize,
}

/// A DMA-BUF group owns every surface it imports. Keep it separate from
/// AneLinear so a one-input kick cannot accidentally leave stale inputs.
pub(crate) struct ProjectionGroup {
    inputs: Vec<Surface>,
    outputs: Vec<Surface>,
    sems: ExternalSemRing,
    prog: AneH16Program,
    quarantined: Arc<AtomicBool>,
    chunk_m: usize,
    stride: usize,
    foreign: bool,
}

impl ProjectionGroup {
    /// Derive the surface shapes from the same projections used for
    /// compilation. The loader checks device limits before issuing LOAD.
    pub(crate) fn compile(
        ctx: &MetalContext,
        dev: &AneDeviceInfo,
        chunk_m: usize,
        inputs: &[usize],
        projections: &[Fp16Projection<'_>],
    ) -> Result<Self> {
        let compiled =
            compile_fp16_projections(dev.chip_family, chunk_m, inputs, projections)?;
        let prog = AneH16Program::load(&dev.path, &compiled.hwx, None)?;
        let stride = surface_row_stride(chunk_m);
        let descriptors = prog.surfaces();
        ensure!(
            descriptors.len() == inputs.len() + projections.len(),
            "ANE returned an unexpected number of projection surfaces"
        );
        let import = |index: usize, channels: usize, input: bool| -> Result<Surface> {
            let desc = descriptors[index];
            ensure!(
                (if input { desc.is_input() } else { desc.is_output() })
                    && desc.size >= channels * stride,
                "invalid ANE projection surface {index}"
            );
            let fd = prog.export_surface_dmabuf(desc.index, input)?;
            let gpu = ctx.import_dma_buf_device_only(fd, desc.size)?;
            Ok(Surface { gpu, channels })
        };
        let outputs = projections
            .iter()
            .enumerate()
            .map(|(i, p)| import(inputs.len() + i, p.channels, false))
            .collect::<Result<_>>()?;
        let inputs = inputs
            .iter()
            .enumerate()
            .map(|(i, &width)| import(i, width, true))
            .collect::<Result<_>>()?;
        Ok(Self {
            inputs,
            outputs,
            sems: ExternalSemRing::new(ctx, SEM_RING_SLOTS)?,
            prog,
            quarantined: Arc::new(AtomicBool::new(false)),
            chunk_m,
            stride,
            foreign: false,
        })
    }

    pub(crate) fn is_healthy(&self) -> bool {
        !self.quarantined.load(Ordering::Acquire)
    }

    pub(crate) fn quarantine(&self) {
        self.quarantined.store(true, Ordering::Release);
    }

    /// The kernel total includes imported surfaces. Count their Vulkan
    /// reservations only once when fitting the layer into both budgets.
    pub(crate) fn resident_bytes(&self) -> (u64, u64) {
        let imported = self
            .inputs
            .iter()
            .chain(&self.outputs)
            .map(|s| s.gpu.reserved_bytes())
            .sum::<usize>();
        (
            imported as u64,
            self.prog.kernel_resident_bytes().saturating_sub(imported) as u64,
        )
    }

    /// Pack each distinct activation once. The caller can encode independent
    /// GPU work before joining the group on the returned pass.
    pub(crate) fn kick_f32<'a>(
        &mut self,
        ctx: &'a MetalContext,
        pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        inputs: &[&Tensor],
        m: usize,
    ) -> Result<(ComputePass<'a>, AneKickHandle)> {
        ensure!(self.is_healthy(), "quarantined ANE projection group");
        ensure!(
            inputs.len() == self.inputs.len() && (1..=self.chunk_m).contains(&m),
            "invalid ANE projection group inputs"
        );
        for (surface, &src) in self.inputs.iter().zip(inputs) {
            if self.foreign {
                pass.external_buffer_acquire(&surface.gpu)?;
            }
            ane_k::pack_f32_to_f16(
                ctx,
                &pass,
                src,
                &surface.gpu,
                m,
                surface.channels,
                self.stride,
            )?;
            pass.external_buffer_release(&surface.gpu)?;
        }
        let sem_slot = self.sems.alloc_slot();
        let (to_ane, to_gpu) = self.sems.pair(sem_slot);
        pass.signal_external_semaphore(to_ane)?;
        let pending = pass.commit()?;
        self.foreign = true;
        let guard = handoff_ane_sync(
            &self.prog,
            pending,
            to_ane,
            to_gpu,
            ring,
            &self.quarantined,
            "projection group",
        )?;
        let handle = AneKickHandle { m, sem_slot, quarantine: guard.into_flag() };
        Ok((ctx.begin()?, handle))
    }

    /// Destinations partition the output channels in order. Each tensor
    /// must fit entirely within one surface. This also covers a single
    /// packed output split across several tensors on older devices.
    pub(crate) fn finish_f32(
        &mut self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        mut outputs: &[(&Tensor, usize)],
        mut handle: AneKickHandle,
    ) -> Result<()> {
        ensure!(
            self.is_healthy()
                && handle
                    .quarantine
                    .as_ref()
                    .is_some_and(|q| Arc::ptr_eq(q, &self.quarantined)),
            "invalid ANE projection group handle"
        );
        let (_, to_gpu) = self.sems.pair(handle.sem_slot);
        pass.wait_external_semaphore(to_gpu)?;
        handle.transfer_to_pass(pass);
        for surface in &self.outputs {
            pass.external_buffer_acquire(&surface.gpu)?;
            let mut offset = 0;
            while offset < surface.channels {
                let (&(dst, width), rest) =
                    outputs.split_first().context("missing ANE projection output")?;
                ensure!(
                    width > 0 && width <= surface.channels - offset,
                    "invalid ANE projection output width"
                );
                ane_k::unpack_f16_to_f32(
                    ctx,
                    pass,
                    &surface.gpu,
                    self.stride,
                    offset,
                    dst,
                    handle.rows(),
                    width,
                )?;
                offset += width;
                outputs = rest;
            }
            pass.external_buffer_release(&surface.gpu)?;
        }
        ensure!(outputs.is_empty(), "extra ANE projection outputs");
        pass.memory_barrier()
    }

    /// Executes this projection group simultaneously across ANE (`0..ane_rows`)
    /// and GPU (`ane_rows..total_m`) via `dma-buf` + `SYNC_FD`. Falls back
    /// cleanly to GPU-only when `ane_rows == 0`.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn run_token_split_f32<'a>(
        &mut self,
        ctx: &'a MetalContext,
        mut pass: ComputePass<'a>,
        ring: &mut PendingRing<'a>,
        inputs: &[&Tensor],
        outputs: &[(&Tensor, usize)],
        ane_rows: usize,
        total_m: usize,
        gpu_tile: usize,
        mut gpu_row_slice: impl FnMut(&ComputePass<'a>, usize, usize) -> Result<()>,
    ) -> Result<ComputePass<'a>> {
        ensure!(
            ane_rows <= total_m && total_m > 0,
            "invalid ANE projection group split ({ane_rows}/{total_m})"
        );
        ensure!(
            inputs.len() == self.inputs.len(),
            "ANE projection group input count {} != {}",
            inputs.len(),
            self.inputs.len()
        );
        if ane_rows == 0 {
            gpu_row_slice(&pass, 0, total_m)?;
            pass.memory_barrier()?;
            return Ok(pass);
        }
        let need_retire = ring.max_in_flight() + 2 >= SEM_RING_SLOTS;
        let tile = gpu_tile.max(1);
        let n_chunks = ane_rows.div_ceil(self.chunk_m);
        let mut gpu_start = ane_rows;
        for idx in 0..n_chunks {
            let row = idx * self.chunk_m;
            let cm = (ane_rows - row).min(self.chunk_m);
            let in_views: Vec<Tensor> = self
                .inputs
                .iter()
                .zip(inputs)
                .map(|(s, &src)| src.view(row * s.channels, &[cm, s.channels]))
                .collect::<Result<_>>()?;
            let in_refs: Vec<&Tensor> = in_views.iter().collect();
            let (next_pass, handle) = self.kick_f32(ctx, pass, ring, &in_refs, cm)?;
            let remaining = total_m - gpu_start;
            let launches = n_chunks - idx;
            let gpu_rows = if remaining == 0 || launches == 1 {
                remaining
            } else {
                let raw = remaining.div_ceil(launches);
                raw.div_ceil(tile).saturating_mul(tile).min(remaining)
            };
            if gpu_rows > 0 {
                gpu_row_slice(&next_pass, gpu_start, gpu_rows)?;
                gpu_start += gpu_rows;
            }
            let out_views: Vec<(Tensor, usize)> = outputs
                .iter()
                .map(|&(dst, width)| Ok((dst.view(row * width, &[cm, width])?, width)))
                .collect::<Result<_>>()?;
            let out_refs: Vec<(&Tensor, usize)> =
                out_views.iter().map(|(t, w)| (t, *w)).collect();
            self.finish_f32(ctx, &next_pass, &out_refs, handle)?;
            if need_retire && idx + 1 < n_chunks {
                if let Err(e) = ring.drain() {
                    self.quarantine();
                    return Err(e);
                }
                next_pass.commit_wait()?;
                pass = ctx.begin()?;
            } else {
                pass = next_pass;
            }
        }
        Ok(pass)
    }
}
