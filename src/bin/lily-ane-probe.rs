//! Hardware probe and microbenchmark for zero-copy ANE <-> Borealis (Vulkan)
//! memory sharing and in-kernel fence handoff on Linux.
//!
//! Subcommands:
//! - `probe`: report Vulkan external memory / semaphore capabilities and every
//!   `/dev/accel/accel*` ANE device.
//! - `dmabuf-roundtrip`: prove Borealis `dma-buf` export -> import zero-copy
//!   sharing + `SYNC_FILE` external semaphore GPU->GPU fencing end-to-end.
//! - `ane-v1-check`: test `ANE_BO_INIT` mmap import into Borealis on ABI v1 (M1).
//! - `ane-h16-run`: load an `.hwx` program onto ABI v3 (M3/M4/M5), test
//!   `ane_h16_mmap` zero-copy import into Borealis, and benchmark ANE -> GPU
//!   handoff vs. copy-mode execution.
//! - `ane-linear-bench`: compile an H16/H17 dense linear (`conv1x1`) `.hwx` on
//!   the fly (FP16, INT8, or INT4), verify against CPU f32 matmul, benchmark
//!   in-place and `dma-buf` + `sync_file` zero-copy Borealis handoff, and
//!   compare against Borealis GPU GEMM on the same shape.

#[cfg(not(target_os = "linux"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("lily-ane-probe is Linux-only (requires accel/ane and Vulkan)");
}

#[cfg(target_os = "linux")]
fn main() -> anyhow::Result<()> {
    linux::run()
}

#[cfg(target_os = "linux")]
mod linux {
    use std::path::PathBuf;
    use std::time::Instant;

    use anyhow::{Context, Result, anyhow, bail, ensure};
    use clap::{Parser, Subcommand, ValueEnum};
    use half::f16;

    use lily::ane::{
        AneH16Program, AneV1Device, DRM_ANE_ABI_V1, DRM_ANE_ABI_V3, DrmAneH16Buffer,
        HwxSections, probe_devices,
    };
    use lily::ane_ffn::{
        AneLinear, AneQuant, DEFAULT_PENDING_RING, PendingRing, compile_weights_with_bias,
    };
    use lily::ane_hwx::{
        WeightMatrix, compile_gelu_mlp, compile_linear_fp16, compile_linear_int4,
        compile_linear_int8, compile_swiglu_ffn, pack_fp16_surface,
        quantize_weights_per_channel_int4, quantize_weights_per_channel_int8,
        unpack_fp16_surface,
    };
    use lily::kernels::gemm::gemm_bf16_nt;
    use lily::metal::MetalContext;
    use lily::tensor::{DType, Tensor};

    #[derive(Clone, Copy, Debug, ValueEnum)]
    enum QuantArg {
        Fp16,
        Int8,
        Int4,
    }

    #[derive(Clone, Copy, Debug, ValueEnum)]
    enum SubgraphKind {
        Swiglu,
        GeluMlp,
    }

    #[derive(Parser)]
    #[command(
        name = "lily-ane-probe",
        about = "Probe and benchmark ANE <-> Borealis zero-copy memory and fence interop"
    )]
    struct Cli {
        #[command(subcommand)]
        cmd: Option<Cmd>,
    }

    #[derive(Subcommand)]
    enum Cmd {
        /// Report Vulkan interop extensions and detected Linux accel/ane nodes.
        Probe,
        /// Self-test Borealis DMA-BUF export/import + SYNC_FILE semaphore chaining.
        DmabufRoundtrip {
            /// Buffer size in bytes (rounded up to a page multiple).
            #[arg(long, default_value_t = 65536)]
            bytes: usize,
            /// Measured iterations after warmup.
            #[arg(long, default_value_t = 20)]
            iters: usize,
        },
        /// Allocate an ABI v1 (H13/M1) ANE BO and test whether Borealis can import its mmap.
        AneV1Check {
            /// Accel node path (defaults to the first ABI v1 ANE node).
            #[arg(long)]
            device: Option<PathBuf>,
            /// BO size in bytes.
            #[arg(long, default_value_t = 65536)]
            bytes: usize,
        },
        /// Load an ABI v3 (.hwx) program, test zero-copy surface import into Borealis, and benchmark.
        AneH16Run {
            /// Compiled .hwx program path.
            #[arg(long)]
            hwx: PathBuf,
            /// Optional directory with prebuilt generic/operation/procedure/text-properties .bin files.
            #[arg(long)]
            sections_dir: Option<PathBuf>,
            /// Optional raw binary input file for input surface 0.
            #[arg(long)]
            input: Option<PathBuf>,
            /// Accel node path (defaults to the first ABI v3 ANE node).
            #[arg(long)]
            device: Option<PathBuf>,
            /// Measured iterations for in-place ANE -> GPU vs copy-mode timing.
            #[arg(long, default_value_t = 20)]
            iters: usize,
        },
        /// Compile an H16/H17 linear (.hwx) layer on the fly, verify, and benchmark ANE vs Borealis.
        AneLinearBench {
            /// Sequence / batch token count M.
            #[arg(long, default_value_t = 256)]
            m: usize,
            /// Input feature dimension K.
            #[arg(long, default_value_t = 1024)]
            k: usize,
            /// Output feature dimension N.
            #[arg(long, default_value_t = 4096)]
            n: usize,
            /// Weight format (fp16, int8, int4).
            #[arg(long, value_enum, default_value_t = QuantArg::Fp16)]
            quant: QuantArg,
            /// Include a deterministic FP16 per-channel bias vector.
            #[arg(long, default_value_t = false)]
            bias: bool,
            /// Accel node path (defaults to the first ABI v3 ANE node).
            #[arg(long)]
            device: Option<PathBuf>,
            /// Measured iterations after warmup.
            #[arg(long, default_value_t = 20)]
            iters: usize,
        },
        /// Compile a fused multi-op subgraph (SwiGLU FFN or GELU MLP), verify CPU f32 parity, and A/B benchmark vs split ANE + GPU activation.
        AneSubgraphBench {
            /// Subgraph kind (swiglu or gelu-mlp).
            #[arg(long, value_enum, default_value_t = SubgraphKind::Swiglu)]
            kind: SubgraphKind,
            /// Sequence / batch token count M.
            #[arg(long, default_value_t = 256)]
            m: usize,
            /// Input dimension (hidden for SwiGLU, in_c for GELU MLP).
            #[arg(long, default_value_t = 2560)]
            in_c: usize,
            /// Intermediate dimension (ff for SwiGLU, mid_c for GELU MLP).
            #[arg(long, default_value_t = 9216)]
            mid_c: usize,
            /// Output dimension (defaults to in_c).
            #[arg(long)]
            out_c: Option<usize>,
            /// Weight format (fp16, int8, int4).
            #[arg(long, value_enum, default_value_t = QuantArg::Int4)]
            quant: QuantArg,
            /// Include deterministic FP16 biases (GELU MLP only).
            #[arg(long, default_value_t = false)]
            bias: bool,
            /// Accel node path (defaults to the first ABI v3 ANE node).
            #[arg(long)]
            device: Option<PathBuf>,
            /// Measured iterations after warmup.
            #[arg(long, default_value_t = 20)]
            iters: usize,
        },
        /// Load an Inkling2Vision mmproj GGUF and benchmark/verify full 640x640 image encoding (GPU vs unfused ANE vs fused GELU MLP subgraphs).
        AneVisionBench {
            /// Path to mmproj GGUF (e.g. dspark-Inkling-2-Mini-Q8_0.gguf).
            #[arg(long)]
            mmproj: PathBuf,
            /// Text hidden dimension (2304 for Inkling 2 Mini).
            #[arg(long, default_value_t = 2304)]
            text_hidden: usize,
            /// Measured encode runs after 1 warmup.
            #[arg(long, default_value_t = 3)]
            runs: usize,
        },
    }

    pub fn run() -> Result<()> {
        let cli = Cli::parse();
        match cli.cmd.unwrap_or(Cmd::Probe) {
            Cmd::Probe => cmd_probe(),
            Cmd::DmabufRoundtrip { bytes, iters } => cmd_dmabuf_roundtrip(bytes, iters),
            Cmd::AneV1Check { device, bytes } => cmd_ane_v1_check(device, bytes),
            Cmd::AneH16Run { hwx, sections_dir, input, device, iters } => {
                cmd_ane_h16_run(hwx, sections_dir, input, device, iters)
            }
            Cmd::AneLinearBench { m, k, n, quant, bias, device, iters } => {
                cmd_ane_linear_bench(m, k, n, quant, bias, device, iters)
            }
            Cmd::AneSubgraphBench {
                kind,
                m,
                in_c,
                mid_c,
                out_c,
                quant,
                bias,
                device,
                iters,
            } => cmd_ane_subgraph_bench(
                kind,
                m,
                in_c,
                mid_c,
                out_c.unwrap_or(in_c),
                quant,
                bias,
                device,
                iters,
            ),
            Cmd::AneVisionBench { mmproj, text_hidden, runs } => {
                cmd_ane_vision_bench(mmproj, text_hidden, runs)
            }
        }
    }

    fn cmd_probe() -> Result<()> {
        println!("== Vulkan / Borealis ==");
        match MetalContext::new() {
            Ok(ctx) => {
                let caps = ctx.external_interop_caps();
                println!("device:                 {}", ctx.device_name());
                println!("matrix_units (16x16):   {}", ctx.matrix_units());
                println!("g16 (M4 tuned):         {}", ctx.g16());
                println!(
                    "host_memory import:     {} (align {} bytes)",
                    caps.host_memory, caps.host_alignment
                );
                println!("dma_buf import/export:  {}", caps.dma_buf);
                println!("queue_family_foreign:   {}", caps.queue_family_foreign);
                println!(
                    "external_semaphore_fd:  {} (sync_file in={} out={}, opaque_fd in={} out={})",
                    caps.external_semaphore_fd,
                    caps.sync_file_import,
                    caps.sync_file_export,
                    caps.opaque_fd_import,
                    caps.opaque_fd_export
                );
            }
            Err(e) => println!("Vulkan unavailable: {e:#}"),
        }

        println!("\n== Linux accel/ane ==");
        let devs = probe_devices()?;
        if devs.is_empty() {
            println!("no /dev/accel/accel* ANE devices found");
        } else {
            for d in &devs {
                println!(
                    "{}: driver={} v{}.{} abi=v{} chip={} in_place={} dmabuf_sync={} drops_snapshot={} ext_surfaces={} wedged={:?} ({})",
                    d.path.display(),
                    d.driver_name,
                    d.drm_major,
                    d.drm_minor,
                    d.abi_version,
                    d.chip_name(),
                    d.supports_h16_in_place(),
                    d.supports_h16_dmabuf_sync() || d.supports_v1_dmabuf_sync(),
                    d.drops_h16_replay_snapshot(),
                    d.supports_h16_external_surfaces(),
                    d.wedged,
                    d.driver_desc,
                );
            }
        }
        Ok(())
    }

    fn cmd_dmabuf_roundtrip(bytes: usize, iters: usize) -> Result<()> {
        let ctx = MetalContext::new().context("initializing Vulkan context")?;
        let caps = ctx.external_interop_caps();
        ensure!(
            caps.dma_buf,
            "device {} lacks dma-buf external memory support",
            ctx.device_name()
        );

        let (src_export, dmabuf_fd) = ctx.new_buffer_exportable_dma_buf(bytes)?;
        let imported = ctx.import_dma_buf(dmabuf_fd, bytes)?;
        let staging = ctx.new_buffer(bytes)?;
        let verify = ctx.new_buffer(bytes)?;

        // Write a deterministic byte pattern into the staging buffer.
        let pattern: Vec<u8> =
            (0..bytes).map(|i| ((i * 31 + 17) & 0xff) as u8).collect();
        // SAFETY: `staging` was allocated for `bytes` bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(
                pattern.as_ptr(),
                staging.contents().as_ptr().cast::<u8>(),
                bytes,
            );
        }

        // Verify zero-copy aliasing: GPU copies staging -> src_export, then GPU reads
        // `imported` (same physical pages via dma-buf) -> `verify`, chained via SYNC_FILE
        // when supported.
        let use_sync_file = caps.sync_file_import && caps.sync_file_export;
        let sem_sig = if use_sync_file {
            Some(ctx.new_external_semaphore_sync_file()?)
        } else {
            None
        };
        let sem_wait = if use_sync_file {
            Some(ctx.new_external_semaphore_sync_file()?)
        } else {
            None
        };

        let run_once = || -> Result<()> {
            if let (Some(sig), Some(wait)) = (&sem_sig, &sem_wait) {
                // Producer pass: write exportable dma-buf and signal SYNC_FILE semaphore.
                let p1 = ctx.begin()?;
                p1.set_short();
                p1.copy_buffer(&staging, 0, &src_export, 0, bytes)?;
                p1.signal_external_semaphore(sig)?;
                let pending1 = p1.commit()?;

                // Wait only until the submitter thread has issued vkQueueSubmit so
                // export_sync_file captures the live fence while the GPU runs.
                pending1.wait_submitted()?;
                let sync_fd = sig.export_sync_file()?;
                wait.import_sync_file(sync_fd)?;

                // Consumer pass: wait on imported SYNC_FILE fence in-kernel, read imported dma-buf.
                let p2 = ctx.begin()?;
                p2.set_short();
                p2.wait_external_semaphore(wait)?;
                p2.copy_buffer(&imported, 0, &verify, 0, bytes)?;
                p2.commit_wait()?;
                pending1.wait()?;
            } else {
                let p1 = ctx.begin()?;
                p1.set_short();
                p1.copy_buffer(&staging, 0, &src_export, 0, bytes)?;
                p1.commit_wait()?;

                let p2 = ctx.begin()?;
                p2.set_short();
                p2.copy_buffer(&imported, 0, &verify, 0, bytes)?;
                p2.commit_wait()?;
            }
            Ok(())
        };

        run_once()?;
        // SAFETY: `verify` was allocated for `bytes` bytes and `run_once` waited for completion.
        let got = unsafe {
            core::slice::from_raw_parts(verify.contents().as_ptr().cast::<u8>(), bytes)
        };
        ensure!(got == pattern.as_slice(), "dma-buf round-trip data mismatch");

        let t0 = Instant::now();
        for _ in 0..iters {
            run_once()?;
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters.max(1) as f64;
        println!(
            "dmabuf-roundtrip OK: device={} bytes={} sync_file={} mean={us:.1} us/iter ({iters} iters)",
            ctx.device_name(),
            bytes,
            use_sync_file
        );
        Ok(())
    }

    fn cmd_ane_v1_check(device: Option<PathBuf>, bytes: usize) -> Result<()> {
        let dev_path = match device {
            Some(p) => p,
            None => probe_devices()?
                .into_iter()
                .find(|d| d.abi_version == DRM_ANE_ABI_V1)
                .map(|d| d.path)
                .ok_or_else(|| {
                    anyhow!("no ABI v1 (H13/M1) /dev/accel/accel* device found")
                })?,
        };
        let ane = AneV1Device::open(&dev_path)?;
        let mut bo = ane.alloc_bo(bytes)?;
        println!(
            "allocated ABI v1 ANE BO on {} ({}): ptr={:p} mapped_len={}",
            dev_path.display(),
            ane.info().chip_name(),
            bo.as_non_null().as_ptr(),
            bo.mapped_len()
        );
        for (i, b) in bo.as_mut_slice().iter_mut().enumerate() {
            *b = ((i * 13 + 7) & 0xff) as u8;
        }

        let ctx = MetalContext::new().context("initializing Vulkan context")?;
        println!(
            "attempting VK_EXT_external_memory_host import into {}...",
            ctx.device_name()
        );
        // SAFETY: `bo` stays mapped for the duration of this check and is dropped after `gpu_buf`.
        match unsafe { ctx.new_buffer_no_copy(bo.as_non_null(), bo.mapped_len()) } {
            Ok(gpu_buf) => {
                let verify = ctx.new_buffer(bo.mapped_len())?;
                let pass = ctx.begin()?;
                pass.set_short();
                pass.copy_buffer(&gpu_buf, 0, &verify, 0, bo.mapped_len())?;
                pass.commit_wait()?;
                // SAFETY: `verify` holds `bo.mapped_len()` bytes.
                let got = unsafe {
                    core::slice::from_raw_parts(
                        verify.contents().as_ptr().cast::<u8>(),
                        bo.mapped_len(),
                    )
                };
                ensure!(
                    got == bo.as_mut_slice(),
                    "GPU readback of ABI v1 ANE BO mismatched"
                );
                println!(
                    "ZERO-COPY OK: Borealis imported ABI v1 ANE BO via VK_EXT_external_memory_host \
                     (gpu_addr={:#x}, {} bytes verified)",
                    gpu_buf.address(),
                    bo.mapped_len()
                );
                drop(gpu_buf);
            }
            Err(e) => {
                println!(
                    "VK_EXT_external_memory_host rejected ABI v1 ANE BO (expected while ane_drm_mmap sets VM_IO): {e:#}"
                );
            }
        }
        Ok(())
    }

    fn cmd_ane_h16_run(
        hwx_path: PathBuf,
        sections_dir: Option<PathBuf>,
        input_path: Option<PathBuf>,
        device: Option<PathBuf>,
        iters: usize,
    ) -> Result<()> {
        let dev_path = match device {
            Some(p) => p,
            None => probe_devices()?
                .into_iter()
                .find(|d| d.abi_version == DRM_ANE_ABI_V3)
                .map(|d| d.path)
                .ok_or_else(|| {
                    anyhow!("no ABI v3 (H15/H16/H17) /dev/accel/accel* device found")
                })?,
        };
        let hwx = std::fs::read(&hwx_path)
            .with_context(|| format!("reading HWX {}", hwx_path.display()))?;
        let prebuilt = match &sections_dir {
            Some(dir) => Some(HwxSections::load_dir(dir)?),
            None => None,
        };
        let prog = AneH16Program::load(&dev_path, &hwx, prebuilt.as_ref())?;
        println!(
            "loaded {} on {} ({}, {} surfaces):",
            hwx_path.display(),
            dev_path.display(),
            prog.info().chip_name(),
            prog.surfaces().len()
        );
        for s in prog.surfaces() {
            println!(
                "  surface[{}]: dir={} ({}) size={} bytes",
                s.index,
                s.direction,
                if s.is_input() { "input" } else { "output" },
                s.size
            );
        }

        let mut maps = Vec::with_capacity(prog.surfaces().len());
        for s in prog.surfaces() {
            maps.push(prog.map_surface(s.index)?);
        }

        // Populate input surfaces (from --input for input 0, or deterministic FP16-safe bytes).
        let input_bytes = match &input_path {
            Some(p) => Some(
                std::fs::read(p).with_context(|| format!("reading {}", p.display()))?,
            ),
            None => None,
        };
        let mut first_input = true;
        for m in &mut maps {
            if m.is_input() {
                // SAFETY: ANE is idle on `prog`.
                let dst = unsafe { m.as_mut_slice()? };
                if first_input && let Some(src) = &input_bytes {
                    ensure!(
                        src.len() == dst.len(),
                        "input file size {} != surface size {}",
                        src.len(),
                        dst.len()
                    );
                    dst.copy_from_slice(src);
                } else {
                    // Deterministic FP16 0.5 (0x3800) fill.
                    for chunk in dst.chunks_exact_mut(2) {
                        chunk.copy_from_slice(&0x3800u16.to_le_bytes());
                    }
                }
                first_input = false;
            }
        }

        let out_idx = maps
            .iter()
            .position(|m| m.is_output())
            .ok_or_else(|| anyhow!("loaded HWX has no output surface"))?;

        // Run once in copy mode as reference baseline.
        let mut copy_bufs_owned: Vec<Vec<u8>> = maps
            .iter()
            .map(|m| {
                if m.is_input() {
                    // SAFETY: ANE is idle on `prog`.
                    unsafe { m.as_slice() }.to_vec()
                } else {
                    vec![0u8; m.byte_len()]
                }
            })
            .collect();
        let copy_descs: Vec<DrmAneH16Buffer> = copy_bufs_owned
            .iter_mut()
            .map(|v| DrmAneH16Buffer {
                ptr: v.as_mut_ptr() as u64,
                size: v.len() as u64,
            })
            .collect();
        // SAFETY: `copy_descs` point to live `copy_bufs_owned` allocations; no concurrent access.
        unsafe { prog.exec_copy(&copy_descs)? };
        let ref_out = copy_bufs_owned[out_idx].clone();

        // Run once in-place and verify byte-exact match against copy mode.
        prog.exec_in_place()?;
        // SAFETY: `exec_in_place` completed before reading output surface.
        ensure!(
            unsafe { maps[out_idx].as_slice() } == ref_out.as_slice(),
            "in-place ANE output differed from copy-mode output"
        );
        println!(
            "in-place ANE execution verified byte-identical to copy mode ({} bytes)",
            ref_out.len()
        );

        // Test zero-copy Borealis import of the mapped ANE output surface via
        // VK_EXT_external_memory_host when supported by the Vulkan device.
        let ctx = MetalContext::new().context("initializing Vulkan context")?;
        println!(
            "testing VK_EXT_external_memory_host import of ANE output surface into {}...",
            ctx.device_name()
        );
        let out_map = &maps[out_idx];
        // SAFETY: `maps` outlives `gpu_out` (dropped before `maps`).
        let gpu_out = match unsafe {
            ctx.new_buffer_no_copy(out_map.as_non_null(), out_map.mapped_len())
        } {
            Ok(b) => b,
            Err(e) => {
                bail!(
                    "Borealis rejected VK_EXT_external_memory_host on ane_h16_mmap output \
                     (use dma-buf export via H16_EXPORT_DMABUF on accel/ane v3.2+): {e:#}"
                );
            }
        };

        let gpu_dst = ctx.new_buffer(out_map.byte_len())?;
        let pass = ctx.begin()?;
        pass.set_short();
        pass.copy_buffer(&gpu_out, 0, &gpu_dst, 0, out_map.byte_len())?;
        pass.commit_wait()?;
        // SAFETY: `gpu_dst` holds `out_map.byte_len()` bytes.
        let gpu_seen = unsafe {
            core::slice::from_raw_parts(
                gpu_dst.contents().as_ptr().cast::<u8>(),
                out_map.byte_len(),
            )
        };
        ensure!(
            gpu_seen == ref_out.as_slice(),
            "zero-copy GPU read of ANE output surface mismatched reference output"
        );
        println!(
            "ZERO-COPY ANE -> BOREALIS VERIFIED: gpu_addr={:#x}, {} bytes byte-identical!",
            gpu_out.address(),
            out_map.byte_len()
        );

        // Benchmark interleaved in-place ANE -> zero-copy GPU vs copy-mode ANE + CPU->GPU copy.
        let t_zc = Instant::now();
        for _ in 0..iters {
            prog.exec_in_place()?;
            let pass = ctx.begin()?;
            pass.set_short();
            pass.copy_buffer(&gpu_out, 0, &gpu_dst, 0, out_map.byte_len())?;
            pass.commit_wait()?;
        }
        let zc_us = t_zc.elapsed().as_secs_f64() * 1e6 / iters.max(1) as f64;

        let gpu_stage = ctx.new_buffer(out_map.byte_len())?;
        let t_cp = Instant::now();
        for _ in 0..iters {
            // SAFETY: `copy_descs` point to live `copy_bufs_owned` allocations.
            unsafe { prog.exec_copy(&copy_descs)? };
            // SAFETY: `gpu_stage` has `out_map.byte_len()` bytes.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    copy_bufs_owned[out_idx].as_ptr(),
                    gpu_stage.contents().as_ptr().cast::<u8>(),
                    out_map.byte_len(),
                );
            }
            let pass = ctx.begin()?;
            pass.set_short();
            pass.copy_buffer(&gpu_stage, 0, &gpu_dst, 0, out_map.byte_len())?;
            pass.commit_wait()?;
        }
        let cp_us = t_cp.elapsed().as_secs_f64() * 1e6 / iters.max(1) as f64;
        println!(
            "benchmark ({iters} iters, {} bytes output): zero-copy ANE->GPU = {zc_us:.1} us, \
             copy-mode ANE+upload->GPU = {cp_us:.1} us",
            out_map.byte_len()
        );

        drop(gpu_out);
        Ok(())
    }

    /// Deterministic splitmix64-derived zero-mean float in `[-scale, +scale]`.
    fn det_val(seed: u64, scale: f32) -> f32 {
        let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        let u = ((x >> 40) as f32) * (1.0 / ((1u32 << 24) as f32)); // [0, 1)
        (2.0 * u - 1.0) * scale
    }

    fn cmd_ane_linear_bench(
        m: usize,
        k: usize,
        n: usize,
        quant: QuantArg,
        with_bias: bool,
        device: Option<PathBuf>,
        iters: usize,
    ) -> Result<()> {
        let dev_info = match device {
            Some(p) => lily::ane::probe_device(&p)?
                .ok_or_else(|| anyhow!("{} is not an ANE accel node", p.display()))?,
            None => probe_devices()?
                .into_iter()
                .find(|d| d.abi_version == DRM_ANE_ABI_V3)
                .ok_or_else(|| {
                    anyhow!("no ABI v3 (H15/H16/H17) /dev/accel/accel* device found")
                })?,
        };
        let chip = dev_info.chip_family;
        println!(
            "target={} ({}, drm v{}.{}, dmabuf_sync={}) shape=[{m}, {k}] -> [{m}, {n}] quant={:?} bias={with_bias}",
            dev_info.path.display(),
            dev_info.chip_name(),
            dev_info.drm_major,
            dev_info.drm_minor,
            dev_info.supports_h16_dmabuf_sync(),
            quant,
        );

        // Generate deterministic zero-mean inputs and weights scaled by 1/sqrt(K) so
        // dot products stay comfortably inside normal FP16 range even at K=9216.
        let x_f16: Vec<u16> = (0..m * k)
            .map(|i| f16::from_f32(det_val(i as u64 ^ 0x1111, 0.5)).to_bits())
            .collect();
        let w_scale = 1.0 / (k as f32).sqrt();
        let w_f32: Vec<f32> =
            (0..n * k).map(|i| det_val(i as u64 ^ 0x2222_0001, w_scale)).collect();
        let bias_f16: Option<Vec<u16>> = with_bias.then(|| {
            (0..n)
                .map(|o| {
                    f16::from_f32(det_val(o as u64 ^ 0x3333_0001, 0.125)).to_bits()
                })
                .collect()
        });

        // Build effective CPU reference weights matching the encoded numeric format.
        let t_compile = Instant::now();
        let (compiled, ref_weights_f32): (lily::ane_hwx::CompiledLinear, Vec<f32>) =
            match quant {
                QuantArg::Fp16 => {
                    let w_f16: Vec<u16> =
                        w_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
                    let ref_w: Vec<f32> =
                        w_f16.iter().map(|&h| f16::from_bits(h).to_f32()).collect();
                    let c = compile_linear_fp16(
                        chip,
                        m,
                        k,
                        n,
                        &w_f16,
                        bias_f16.as_deref(),
                    )?;
                    (c, ref_w)
                }
                QuantArg::Int8 => {
                    let (codes, scales) =
                        quantize_weights_per_channel_int8(&w_f32, n, k)?;
                    let c = compile_linear_int8(
                        chip,
                        m,
                        k,
                        n,
                        &codes,
                        &scales,
                        bias_f16.as_deref(),
                    )?;
                    let mut ref_w = vec![0.0f32; n * k];
                    for o in 0..n {
                        let s = scales[o];
                        for i in 0..k {
                            ref_w[o * k + i] = f32::from(codes[o * k + i]) * s;
                        }
                    }
                    (c, ref_w)
                }
                QuantArg::Int4 => {
                    let (codes, scales) =
                        quantize_weights_per_channel_int4(&w_f32, n, k)?;
                    let c = compile_linear_int4(
                        chip,
                        m,
                        k,
                        n,
                        &codes,
                        &scales,
                        bias_f16.as_deref(),
                    )?;
                    let mut ref_w = vec![0.0f32; n * k];
                    for o in 0..n {
                        let s = scales[o];
                        for i in 0..k {
                            ref_w[o * k + i] = f32::from(codes[o * k + i]) * s;
                        }
                    }
                    (c, ref_w)
                }
            };
        let compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;
        println!(
            "compiled HWX in {compile_ms:.1} ms: {} tasks (slices={:?}), kernel={:.2} MiB, \
             l2={:.1} KiB, hwx={:.2} MiB, direct={}",
            compiled.slices.len(),
            if compiled.slices.len() <= 8 {
                compiled.slices.as_slice()
            } else {
                &compiled.slices[..8]
            },
            compiled.kernel_bytes as f64 / (1024.0 * 1024.0),
            compiled.l2_use_bytes as f64 / 1024.0,
            compiled.hwx.len() as f64 / (1024.0 * 1024.0),
            compiled.direct,
        );

        let prog = AneH16Program::load(&dev_info.path, &compiled.hwx, None)?;
        let in_idx = prog
            .surfaces()
            .iter()
            .position(|s| s.is_input())
            .ok_or_else(|| anyhow!("loaded HWX has no input surface"))?;
        let out_idx = prog
            .surfaces()
            .iter()
            .position(|s| s.is_output())
            .ok_or_else(|| anyhow!("loaded HWX has no output surface"))?;

        let mut in_map = prog.map_surface(in_idx)?;
        let out_map = prog.map_surface(out_idx)?;
        // SAFETY: ANE is idle on `prog`.
        pack_fp16_surface(&x_f16, m, k, unsafe { in_map.as_mut_slice()? })?;

        // Run once in-place and verify output against CPU f32 matmul reference.
        prog.exec_in_place()?;
        let mut ane_out_f16 = vec![0u16; m * n];
        // SAFETY: `exec_in_place` completed before reading output surface.
        let out_slice = unsafe { out_map.as_slice() };
        unpack_fp16_surface(out_slice, m, n, &mut ane_out_f16)?;
        let ane_out_bytes = out_slice.to_vec();

        // Check every output channel across evenly spaced rows (all rows for smaller shapes).
        let max_verify_rows = (64_000_000usize / (k * n).max(1)).max(4).min(m);
        let verify_rows: Vec<usize> = if max_verify_rows >= m {
            (0..m).collect()
        } else {
            (0..max_verify_rows)
                .map(|i| i * (m - 1) / (max_verify_rows - 1).max(1))
                .collect()
        };
        let x_f32_row = |row: usize| -> Vec<f32> {
            x_f16[row * k..(row + 1) * k]
                .iter()
                .map(|&h| f16::from_bits(h).to_f32())
                .collect()
        };
        let mut max_abs_err = 0.0f64;
        let mut max_rel_err = 0.0f64;
        let mut sum_sq_err = 0.0f64;
        let mut ref_norm_sq = 0.0f64;
        let mut checked = 0usize;
        for &row in &verify_rows {
            let xr = x_f32_row(row);
            for o in 0..n {
                let wr = &ref_weights_f32[o * k..(o + 1) * k];
                let mut acc = 0.0f64;
                for i in 0..k {
                    acc += f64::from(xr[i]) * f64::from(wr[i]);
                }
                if let Some(b) = &bias_f16 {
                    acc += f64::from(f16::from_bits(b[o]).to_f32());
                }
                let got = f64::from(f16::from_bits(ane_out_f16[row * n + o]).to_f32());
                let abs_e = (got - acc).abs();
                let rel_e = abs_e / acc.abs().max(1e-3);
                max_abs_err = max_abs_err.max(abs_e);
                max_rel_err = max_rel_err.max(rel_e);
                sum_sq_err += abs_e * abs_e;
                ref_norm_sq += acc * acc;
                checked += 1;
            }
        }
        let rmse = (sum_sq_err / checked.max(1) as f64).sqrt();
        let rel_l2 = (sum_sq_err / ref_norm_sq.max(1e-12)).sqrt();
        println!(
            "CPU f32 parity ({}/{} rows x {n} cols): max_abs={max_abs_err:.4e}, \
             max_rel={max_rel_err:.4e}, rmse={rmse:.4e}, rel_l2={rel_l2:.4e}",
            verify_rows.len(),
            m
        );

        // Benchmark ANE in-place execution.
        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
        for _ in 0..2 {
            prog.exec_in_place()?;
        }
        let t_ane = Instant::now();
        for _ in 0..iters {
            prog.exec_in_place()?;
        }
        let ane_s = t_ane.elapsed().as_secs_f64() / iters.max(1) as f64;
        let ane_us = ane_s * 1e6;
        let ane_tflops = flops / (ane_s * 1e12);
        let ane_bw_gbs = (compiled.kernel_bytes as f64) / (ane_s * 1e9);
        println!(
            "ANE in-place ({iters} iters): mean={ane_us:.1} us ({ane_tflops:.2} TFLOP/s, \
             {ane_bw_gbs:.1} GB/s kernel)"
        );

        // End-to-end zero-copy dma-buf + sync_file ANE <-> Borealis test & GPU GEMM comparison.
        match MetalContext::new() {
            Ok(ctx) => {
                let caps = ctx.external_interop_caps();
                if prog.info().supports_h16_dmabuf_sync()
                    && caps.dma_buf
                    && caps.queue_family_foreign
                    && caps.sync_file_import
                    && caps.sync_file_export
                {
                    let in_dmabuf = prog.export_surface_dmabuf(in_idx, true)?;
                    let out_dmabuf = prog.export_surface_dmabuf(out_idx, false)?;
                    let gpu_ane_in = ctx
                        .import_dma_buf_device_only(in_dmabuf, in_map.mapped_len())?;
                    let gpu_ane_out = ctx
                        .import_dma_buf_device_only(out_dmabuf, out_map.mapped_len())?;

                    let gpu_stage_in = ctx.new_buffer(in_map.byte_len())?;
                    // SAFETY: `gpu_stage_in` holds `in_map.byte_len()` bytes and ANE is idle.
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            in_map.as_slice().as_ptr(),
                            gpu_stage_in.contents().as_ptr().cast::<u8>(),
                            in_map.byte_len(),
                        );
                    }
                    let gpu_verify_out = ctx.new_buffer(out_map.byte_len())?;
                    let sem_gpu_to_ane = ctx.new_external_semaphore_sync_file()?;
                    let sem_ane_to_gpu = ctx.new_external_semaphore_sync_file()?;

                    let run_chained = || -> Result<()> {
                        // 1. GPU writes ANE input dma-buf, releases to external, and exports SYNC_FILE fence.
                        let p1 = ctx.begin()?;
                        p1.set_short();
                        p1.copy_buffer(
                            &gpu_stage_in,
                            0,
                            &gpu_ane_in,
                            0,
                            in_map.byte_len(),
                        )?;
                        p1.external_buffer_release(&gpu_ane_in)?;
                        p1.signal_external_semaphore(&sem_gpu_to_ane)?;
                        let pending1 = p1.commit()?;
                        pending1.wait_submitted()?;
                        let fd_in = sem_gpu_to_ane.export_sync_file()?;

                        // 2. ANE waits in-kernel on `fd_in` (if not already signaled), executes in-place, returns `fd_out`.
                        let fd_out =
                            prog.exec_sync(fd_in.as_ref(), true)?.ok_or_else(|| {
                                anyhow!("H16_EXEC_SYNC returned no out_fence")
                            })?;
                        let fd_check = lily::ane::dup_fd_cloexec(&fd_out)?;

                        // 3. GPU waits in-kernel on `fd_out`, reacquires input+output dma-bufs, reads zero-copy, and releases output.
                        sem_ane_to_gpu.import_sync_file(Some(fd_out))?;
                        let p2 = ctx.begin()?;
                        p2.set_short();
                        p2.wait_external_semaphore(&sem_ane_to_gpu)?;
                        p2.external_buffer_acquire(&gpu_ane_in)?;
                        p2.external_buffer_acquire(&gpu_ane_out)?;
                        p2.copy_buffer(
                            &gpu_ane_out,
                            0,
                            &gpu_verify_out,
                            0,
                            out_map.byte_len(),
                        )?;
                        p2.external_buffer_release(&gpu_ane_out)?;
                        p2.commit_wait()?;
                        pending1.wait()?;
                        lily::ane::sync_file_wait_and_check(&fd_check, 10_000)?;
                        Ok(())
                    };

                    run_chained()?;
                    // SAFETY: `gpu_verify_out` has `out_map.byte_len()` bytes and `p2` waited.
                    let gpu_seen = unsafe {
                        core::slice::from_raw_parts(
                            gpu_verify_out.contents().as_ptr().cast::<u8>(),
                            out_map.byte_len(),
                        )
                    };
                    ensure!(
                        gpu_seen == ane_out_bytes.as_slice(),
                        "zero-copy dma-buf+sync_file GPU->ANE->GPU output mismatched"
                    );

                    // `run_chained` reacquired `gpu_ane_in` onto Vulkan; release it back to
                    // `VK_QUEUE_FAMILY_FOREIGN_EXT` before the ANE-only benchmark reads it.
                    let p_rel = ctx.begin()?;
                    p_rel.set_short();
                    p_rel.external_buffer_release(&gpu_ane_in)?;
                    p_rel.commit_wait()?;

                    // Benchmark ANE->GPU zero-copy handoff (H16_EXEC_SYNC -> SYNC_FILE -> GPU read).
                    let run_ane_to_gpu = || -> Result<()> {
                        let fd_out = prog.exec_sync(None, true)?.ok_or_else(|| {
                            anyhow!("H16_EXEC_SYNC returned no out_fence")
                        })?;
                        let fd_check = lily::ane::dup_fd_cloexec(&fd_out)?;
                        sem_ane_to_gpu.import_sync_file(Some(fd_out))?;
                        let p = ctx.begin()?;
                        p.set_short();
                        p.wait_external_semaphore(&sem_ane_to_gpu)?;
                        p.external_buffer_acquire(&gpu_ane_out)?;
                        p.copy_buffer(
                            &gpu_ane_out,
                            0,
                            &gpu_verify_out,
                            0,
                            out_map.byte_len(),
                        )?;
                        p.external_buffer_release(&gpu_ane_out)?;
                        p.commit_wait()?;
                        lily::ane::sync_file_wait_and_check(&fd_check, 10_000)?;
                        Ok(())
                    };
                    run_ane_to_gpu()?;
                    let t_chain = Instant::now();
                    for _ in 0..iters {
                        run_ane_to_gpu()?;
                    }
                    let chain_us =
                        t_chain.elapsed().as_secs_f64() * 1e6 / iters.max(1) as f64;
                    println!(
                        "ZERO-COPY DMABUF+SYNC_FILE VERIFIED (GPU->ANE->GPU byte-exact): \
                         ANE->GPU fenced handoff mean={chain_us:.1} us ({iters} iters)"
                    );
                } else {
                    println!(
                        "skipping dma-buf+sync_file interop check (ane_dmabuf_sync={}, vk_dma_buf={}, vk_sync_file={}/{})",
                        prog.info().supports_h16_dmabuf_sync(),
                        caps.dma_buf,
                        caps.sync_file_import,
                        caps.sync_file_export
                    );
                }

                // Compare against Borealis GPU dense GEMM on the same (M, K, N) shape.
                let a_gpu = Tensor::zeros(&ctx, &[m, k], DType::BF16)?;
                let b_gpu = Tensor::zeros(&ctx, &[n, k], DType::BF16)?;
                let c_gpu = Tensor::zeros(&ctx, &[m, n], DType::BF16)?;
                let run_gpu = || -> Result<()> {
                    let pass = ctx.begin()?;
                    pass.set_short();
                    gemm_bf16_nt(&ctx, &pass, &a_gpu, &b_gpu, &c_gpu)?;
                    pass.commit_wait()?;
                    Ok(())
                };
                match run_gpu() {
                    Ok(()) => {
                        let _ = run_gpu();
                        let t_gpu = Instant::now();
                        for _ in 0..iters {
                            run_gpu()?;
                        }
                        let gpu_s = t_gpu.elapsed().as_secs_f64() / iters.max(1) as f64;
                        let gpu_us = gpu_s * 1e6;
                        let gpu_tflops = flops / (gpu_s * 1e12);
                        println!(
                            "Borealis GPU BF16 GEMM ({}, {iters} iters): mean={gpu_us:.1} us \
                             ({gpu_tflops:.2} TFLOP/s, ANE/GPU speedup={:.2}x)",
                            ctx.device_name(),
                            gpu_us / ane_us.max(1e-6),
                        );
                    }
                    Err(e) => {
                        println!(
                            "Borealis GPU BF16 GEMM unavailable on {}: {e:#}",
                            ctx.device_name()
                        );
                    }
                }
            }
            Err(e) => println!("Vulkan unavailable for Borealis comparison: {e:#}"),
        }

        Ok(())
    }

    fn gelu_erf_f64(x: f64) -> f64 {
        let z = x * std::f64::consts::FRAC_1_SQRT_2;
        let sign = if z < 0.0 { -1.0 } else { 1.0 };
        let a = z.abs();
        let t = 1.0 / (1.0 + 0.3275911 * a);
        let poly = t
            * (0.254829592
                + t * (-0.284496736
                    + t * (1.421413741
                        + t * (-1.453152027 + t * 1.061405429))));
        let erf = sign * (1.0 - poly * (-a * a).exp());
        0.5 * x * (1.0 + erf)
    }

    #[allow(clippy::too_many_arguments)]
    fn cmd_ane_subgraph_bench(
        kind: SubgraphKind,
        m: usize,
        in_c: usize,
        mid_c: usize,
        out_c: usize,
        quant: QuantArg,
        with_bias: bool,
        device: Option<PathBuf>,
        iters: usize,
    ) -> Result<()> {
        ensure!(
            m > 0 && in_c > 0 && mid_c > 0 && out_c > 0,
            "subgraph dimensions must be non-zero (m={m}, in_c={in_c}, mid_c={mid_c}, out_c={out_c})"
        );
        if matches!(kind, SubgraphKind::Swiglu) {
            ensure!(
                out_c == in_c,
                "SwiGLU FFN requires out_c == in_c (got in_c={in_c}, out_c={out_c})"
            );
        }
        let checked_alloc_len = |count: usize, elem_bytes: usize, label: &str| -> Result<usize> {
            let bytes = count
                .checked_mul(elem_bytes)
                .ok_or_else(|| anyhow!("{label} byte size overflow ({count} x {elem_bytes})"))?;
            ensure!(
                bytes <= isize::MAX as usize,
                "{label} byte size {bytes} exceeds maximum allocation"
            );
            Ok(count)
        };
        let x_len = checked_alloc_len(
            m.checked_mul(in_c)
                .ok_or_else(|| anyhow!("input size overflow ({m} x {in_c})"))?,
            std::mem::size_of::<f32>(),
            "subgraph input",
        )?;
        let w1_len = checked_alloc_len(
            mid_c
                .checked_mul(in_c)
                .ok_or_else(|| anyhow!("up/gate weight size overflow ({mid_c} x {in_c})"))?,
            std::mem::size_of::<f32>(),
            "subgraph up/gate weights",
        )?;
        let w2_len = checked_alloc_len(
            out_c
                .checked_mul(mid_c)
                .ok_or_else(|| anyhow!("down weight size overflow ({out_c} x {mid_c})"))?,
            std::mem::size_of::<f32>(),
            "subgraph down weights",
        )?;
        let y_len = checked_alloc_len(
            m.checked_mul(out_c)
                .ok_or_else(|| anyhow!("output size overflow ({m} x {out_c})"))?,
            std::mem::size_of::<f32>(),
            "subgraph output",
        )?;
        let _ = checked_alloc_len(mid_c, std::mem::size_of::<f64>(), "subgraph mid buffer")?;
        let _ = checked_alloc_len(out_c, std::mem::size_of::<f32>(), "subgraph bias")?;
        let dev_info = match device {
            Some(p) => lily::ane::probe_device(&p)?
                .ok_or_else(|| anyhow!("{} is not an ANE accel node", p.display()))?,
            None => probe_devices()?
                .into_iter()
                .find(|d| d.abi_version == DRM_ANE_ABI_V3)
                .ok_or_else(|| {
                    anyhow!("no ABI v3 (H15/H16/H17) /dev/accel/accel* device found")
                })?,
        };
        let chip = dev_info.chip_family;
        let ane_quant = match quant {
            QuantArg::Fp16 => AneQuant::Fp16,
            QuantArg::Int8 => AneQuant::Int8,
            QuantArg::Int4 => AneQuant::Int4,
        };
        println!(
            "target={} ({}, drm v{}.{}, dmabuf_sync={}) kind={:?} shape=[{m}, {in_c}] -> {mid_c} -> [{m}, {out_c}] quant={:?} bias={with_bias}",
            dev_info.path.display(),
            dev_info.chip_name(),
            dev_info.drm_major,
            dev_info.drm_minor,
            dev_info.supports_h16_dmabuf_sync(),
            kind,
            quant,
        );

        let x_f16: Vec<u16> = (0..x_len)
            .map(|i| f16::from_f32(det_val(i as u64 ^ 0x1111, 0.5)).to_bits())
            .collect();
        let x_f32: Vec<f32> = x_f16.iter().map(|&h| f16::from_bits(h).to_f32()).collect();

        let w1_scale = 1.0 / (in_c as f32).sqrt();
        let w2_scale = 1.0 / (mid_c as f32).sqrt();
        let w_gate_f32: Vec<f32> = if matches!(kind, SubgraphKind::Swiglu) {
            (0..w1_len)
                .map(|i| det_val(i as u64 ^ 0x2222_0001, w1_scale))
                .collect()
        } else {
            Vec::new()
        };
        let w_up_f32: Vec<f32> = (0..w1_len)
            .map(|i| det_val(i as u64 ^ 0x3333_0001, w1_scale))
            .collect();
        let w_down_f32: Vec<f32> = (0..w2_len)
            .map(|i| det_val(i as u64 ^ 0x4444_0001, w2_scale))
            .collect();
        let b_up_f32: Option<Vec<f32>> =
            (matches!(kind, SubgraphKind::GeluMlp) && with_bias).then(|| {
                (0..mid_c).map(|o| det_val(o as u64 ^ 0x5555_0001, 0.125)).collect()
            });
        let b_down_f32: Option<Vec<f32>> =
            (matches!(kind, SubgraphKind::GeluMlp) && with_bias).then(|| {
                (0..out_c).map(|o| det_val(o as u64 ^ 0x6666_0001, 0.125)).collect()
            });
        let b_up_f16: Option<Vec<u16>> = b_up_f32
            .as_ref()
            .map(|v| v.iter().map(|&x| f16::from_f32(x).to_bits()).collect());
        let b_down_f16: Option<Vec<u16>> = b_down_f32
            .as_ref()
            .map(|v| v.iter().map(|&x| f16::from_f32(x).to_bits()).collect());

        // Quantize once so CPU reference uses the exact encoded weight values.
        enum OwnedW {
            Fp16(Vec<u16>),
            Int8(Vec<i8>, Vec<f32>),
            Int4(Vec<i8>, Vec<f32>),
        }
        impl OwnedW {
            fn as_wm<'a>(&'a self, bias: Option<&'a [u16]>) -> WeightMatrix<'a> {
                match self {
                    Self::Fp16(h) => WeightMatrix::Fp16 { weights: h, bias },
                    Self::Int8(c, s) => WeightMatrix::Int8 { codes: c, scales: s, bias },
                    Self::Int4(c, s) => WeightMatrix::Int4 { codes: c, scales: s, bias },
                }
            }
        }
        let encode_w = |w: &[f32], n: usize, k: usize| -> Result<(OwnedW, Vec<f32>)> {
            match quant {
                QuantArg::Fp16 => {
                    let h: Vec<u16> =
                        w.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
                    let r: Vec<f32> =
                        h.iter().map(|&u| f16::from_bits(u).to_f32()).collect();
                    Ok((OwnedW::Fp16(h), r))
                }
                QuantArg::Int8 => {
                    let (c, s) = quantize_weights_per_channel_int8(w, n, k)?;
                    let mut r = vec![0.0f32; n * k];
                    for o in 0..n {
                        for i in 0..k {
                            r[o * k + i] = f32::from(c[o * k + i]) * s[o];
                        }
                    }
                    Ok((OwnedW::Int8(c, s), r))
                }
                QuantArg::Int4 => {
                    let (c, s) = quantize_weights_per_channel_int4(w, n, k)?;
                    let mut r = vec![0.0f32; n * k];
                    for o in 0..n {
                        for i in 0..k {
                            r[o * k + i] = f32::from(c[o * k + i]) * s[o];
                        }
                    }
                    Ok((OwnedW::Int4(c, s), r))
                }
            }
        };

        let t_compile = Instant::now();
        let (compiled, ref_gate, ref_up, ref_down) = match kind {
            SubgraphKind::Swiglu => {
                let (wg, rg) = encode_w(&w_gate_f32, mid_c, in_c)?;
                let (wu, ru) = encode_w(&w_up_f32, mid_c, in_c)?;
                let (wd, rd) = encode_w(&w_down_f32, out_c, mid_c)?;
                let c = compile_swiglu_ffn(
                    chip,
                    m,
                    in_c,
                    mid_c,
                    wg.as_wm(None),
                    wu.as_wm(None),
                    wd.as_wm(None),
                )?;
                (c, Some(rg), ru, rd)
            }
            SubgraphKind::GeluMlp => {
                let (wu, ru) = encode_w(&w_up_f32, mid_c, in_c)?;
                let (wd, rd) = encode_w(&w_down_f32, out_c, mid_c)?;
                let c = compile_gelu_mlp(
                    chip,
                    m,
                    in_c,
                    mid_c,
                    out_c,
                    wu.as_wm(b_up_f16.as_deref()),
                    wd.as_wm(b_down_f16.as_deref()),
                )?;
                (c, None, ru, rd)
            }
        };
        let compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;
        println!(
            "compiled subgraph HWX in {compile_ms:.1} ms: {} tasks, l2_peak={:.1} KiB, \
             scratch={:.2} MiB, kernel={:.2} MiB, hwx={:.2} MiB",
            compiled.task_count,
            compiled.l2_peak_bytes as f64 / 1024.0,
            compiled.scratch_bytes as f64 / (1024.0 * 1024.0),
            compiled.kernel_bytes as f64 / (1024.0 * 1024.0),
            compiled.hwx.len() as f64 / (1024.0 * 1024.0),
        );

        let prog = AneH16Program::load(&dev_info.path, &compiled.hwx, None)?;
        let in_idx = prog
            .surfaces()
            .iter()
            .position(|s| s.is_input())
            .ok_or_else(|| anyhow!("loaded subgraph HWX has no input surface"))?;
        let out_idx = prog
            .surfaces()
            .iter()
            .position(|s| s.is_output())
            .ok_or_else(|| anyhow!("loaded subgraph HWX has no output surface"))?;
        println!(
            "loaded subgraph: {} reported surfaces (in={in_idx} {} B, out={out_idx} {} B)",
            prog.surfaces().len(),
            prog.surfaces()[in_idx].size,
            prog.surfaces()[out_idx].size,
        );

        let mut in_map = prog.map_surface(in_idx)?;
        let out_map = prog.map_surface(out_idx)?;
        // SAFETY: ANE is idle on `prog`.
        pack_fp16_surface(&x_f16, m, in_c, unsafe { in_map.as_mut_slice()? })?;

        prog.exec_in_place()?;
        let mut ane_out_f16 = vec![0u16; y_len];
        // SAFETY: `exec_in_place` finished before reading output surface.
        unpack_fp16_surface(unsafe { out_map.as_slice() }, m, out_c, &mut ane_out_f16)?;

        // Check evenly spaced rows against exact CPU f64 reference.
        let work_per_row =
            in_c.saturating_add(out_c).saturating_mul(mid_c).max(1);
        let max_verify_rows = (32_000_000usize / work_per_row).max(4).min(m);
        let verify_rows: Vec<usize> = if max_verify_rows >= m {
            (0..m).collect()
        } else {
            (0..max_verify_rows)
                .map(|i| i * (m - 1) / (max_verify_rows - 1).max(1))
                .collect()
        };
        let mut max_abs_err = 0.0f64;
        let mut sum_sq_err = 0.0f64;
        let mut ref_norm_sq = 0.0f64;
        let mut got_norm_sq = 0.0f64;
        let mut dot_prod = 0.0f64;
        let mut checked = 0usize;
        let mut mid_buf = vec![0.0f64; mid_c];
        for &row in &verify_rows {
            let xr = &x_f32[row * in_c..(row + 1) * in_c];
            match kind {
                SubgraphKind::Swiglu => {
                    let rg = ref_gate.as_ref().unwrap();
                    for j in 0..mid_c {
                        let gr = &rg[j * in_c..(j + 1) * in_c];
                        let ur = &ref_up[j * in_c..(j + 1) * in_c];
                        let mut g = 0.0f64;
                        let mut u = 0.0f64;
                        for i in 0..in_c {
                            let xv = f64::from(xr[i]);
                            g += xv * f64::from(gr[i]);
                            u += xv * f64::from(ur[i]);
                        }
                        mid_buf[j] = (g / (1.0 + (-g).exp())) * u;
                    }
                }
                SubgraphKind::GeluMlp => {
                    for j in 0..mid_c {
                        let ur = &ref_up[j * in_c..(j + 1) * in_c];
                        let mut u = 0.0f64;
                        for i in 0..in_c {
                            u += f64::from(xr[i]) * f64::from(ur[i]);
                        }
                        if let Some(b) = &b_up_f16 {
                            u += f64::from(f16::from_bits(b[j]).to_f32());
                        }
                        mid_buf[j] = gelu_erf_f64(u);
                    }
                }
            }
            for o in 0..out_c {
                let dr = &ref_down[o * mid_c..(o + 1) * mid_c];
                let mut acc = 0.0f64;
                for j in 0..mid_c {
                    acc += mid_buf[j] * f64::from(dr[j]);
                }
                if let Some(b) = &b_down_f16 {
                    acc += f64::from(f16::from_bits(b[o]).to_f32());
                }
                let got = f64::from(f16::from_bits(ane_out_f16[row * out_c + o]).to_f32());
                let abs_e = (got - acc).abs();
                max_abs_err = max_abs_err.max(abs_e);
                sum_sq_err += abs_e * abs_e;
                ref_norm_sq += acc * acc;
                got_norm_sq += got * got;
                dot_prod += acc * got;
                checked += 1;
            }
        }
        let rmse = (sum_sq_err / checked.max(1) as f64).sqrt();
        let rel_l2 = (sum_sq_err / ref_norm_sq.max(1e-12)).sqrt();
        let cosine = dot_prod / (ref_norm_sq.sqrt() * got_norm_sq.sqrt()).max(1e-12);
        println!(
            "CPU f64 parity ({}/{} rows x {out_c} cols): max_abs={max_abs_err:.4e}, \
             rmse={rmse:.4e}, rel_l2={rel_l2:.4e}, cos={cosine:.6}",
            verify_rows.len(),
            m
        );

        let flops = match kind {
            SubgraphKind::Swiglu => {
                2.0 * (m as f64) * (2.0 * (in_c as f64) * (mid_c as f64) + (mid_c as f64) * (out_c as f64))
            }
            SubgraphKind::GeluMlp => {
                2.0 * (m as f64) * ((in_c as f64) * (mid_c as f64) + (mid_c as f64) * (out_c as f64))
            }
        };
        for _ in 0..2 {
            prog.exec_in_place()?;
        }
        let t_ane = Instant::now();
        for _ in 0..iters {
            prog.exec_in_place()?;
        }
        let ane_s = t_ane.elapsed().as_secs_f64() / iters.max(1) as f64;
        println!(
            "Fused subgraph ANE in-place ({iters} iters): mean={:.1} us ({:.2} TFLOP/s)",
            ane_s * 1e6,
            flops / (ane_s * 1e12),
        );

        // End-to-end Borealis dma-buf + sync_file comparison: fused subgraph vs split 2-prog + GPU act.
        drop(out_map);
        drop(in_map);
        drop(prog);
        if let Ok(ctx) = MetalContext::new() {
            let caps = ctx.external_interop_caps();
            let dmabuf_sync = dev_info.supports_h16_dmabuf_sync()
                && caps.dma_buf
                && caps.queue_family_foreign
                && caps.sync_file_import
                && caps.sync_file_export;
            let tx = Tensor::from_f32(&ctx, &x_f32, &[m, in_c])?;
            let ty_fused = Tensor::zeros(&ctx, &[m, out_c], DType::F32)?;
            let mut fused_lin = AneLinear::load_hwx(
                &ctx,
                &dev_info.path,
                &compiled.hwx,
                m,
                in_c,
                out_c,
                dmabuf_sync,
            )?;
            let run_fused = |lin: &mut AneLinear| -> Result<()> {
                let pass = ctx.begin()?;
                pass.set_short();
                let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
                let next = lin.run(
                    &ctx,
                    pass,
                    &mut ring,
                    |c| {
                        let p = c.begin()?;
                        p.set_short();
                        Ok(p)
                    },
                    &tx,
                    m,
                    &[(&ty_fused, 0, out_c)],
                    |_| Ok(()),
                )?;
                ring.push(next.commit()?)?;
                ring.wait_all()
            };
            run_fused(&mut fused_lin)?;
            run_fused(&mut fused_lin)?;
            let t_f = Instant::now();
            for _ in 0..iters {
                run_fused(&mut fused_lin)?;
            }
            let fused_us = t_f.elapsed().as_secs_f64() * 1e6 / iters.max(1) as f64;
            println!(
                "Fused subgraph GPU<->ANE e2e (dmabuf_sync={dmabuf_sync}, {iters} iters): mean={fused_us:.1} us ({:.2} TFLOP/s)",
                flops / ((fused_us * 1e-6) * 1e12),
            );
            drop(fused_lin);

            if matches!(kind, SubgraphKind::GeluMlp) {
                let up_hwx = compile_weights_with_bias(
                    chip,
                    ane_quant,
                    m,
                    in_c,
                    mid_c,
                    &w_up_f32,
                    b_up_f32.as_deref(),
                )?;
                let down_hwx = compile_weights_with_bias(
                    chip,
                    ane_quant,
                    m,
                    mid_c,
                    out_c,
                    &w_down_f32,
                    b_down_f32.as_deref(),
                )?;
                let mut up_lin = AneLinear::load_hwx(
                    &ctx,
                    &dev_info.path,
                    &up_hwx,
                    m,
                    in_c,
                    mid_c,
                    dmabuf_sync,
                )?;
                let mut down_lin = AneLinear::load_hwx(
                    &ctx,
                    &dev_info.path,
                    &down_hwx,
                    m,
                    mid_c,
                    out_c,
                    dmabuf_sync,
                )?;
                let ty_split = Tensor::zeros(&ctx, &[m, out_c], DType::F32)?;
                let run_split =
                    |u: &mut AneLinear, d: &mut AneLinear| -> Result<()> {
                        let pass = ctx.begin()?;
                        pass.set_short();
                        let mut ring = PendingRing::new(DEFAULT_PENDING_RING);
                        let next = AneLinear::run_gelu_erf_pair(
                            u,
                            d,
                            &ctx,
                            pass,
                            &mut ring,
                            |c| {
                                let p = c.begin()?;
                                p.set_short();
                                Ok(p)
                            },
                            &tx,
                            &ty_split,
                            m,
                        )?;
                        ring.push(next.commit()?)?;
                        ring.wait_all()
                    };
                run_split(&mut up_lin, &mut down_lin)?;
                run_split(&mut up_lin, &mut down_lin)?;
                let t_s = Instant::now();
                for _ in 0..iters {
                    run_split(&mut up_lin, &mut down_lin)?;
                }
                let split_us =
                    t_s.elapsed().as_secs_f64() * 1e6 / iters.max(1) as f64;
                println!(
                    "Unfused 2-prog GELU MLP e2e ({iters} iters): mean={split_us:.1} us (fused speedup={:.2}x)",
                    split_us / fused_us.max(1e-6),
                );
            }
        }

        Ok(())
    }

    fn cmd_ane_vision_bench(
        mmproj: PathBuf,
        text_hidden: usize,
        runs: usize,
    ) -> Result<()> {
        let ctx = MetalContext::new().context("initializing Vulkan context")?;
        let t0 = Instant::now();
        let vision = lily::inkling2::vision::Inkling2Vision::load(&ctx, &mmproj, text_hidden)?;
        let load_s = t0.elapsed().as_secs_f64();
        let patch_size = vision.cfg.patch_size;
        let image_size = vision.cfg.image_size;
        ensure!(
            patch_size > 0 && image_size >= patch_size && image_size % patch_size == 0,
            "invalid vision image/patch geometry ({image_size} / {patch_size})"
        );
        let grid = image_size / patch_size;
        let patch_dim = patch_size
            .checked_mul(patch_size)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| anyhow!("vision patch_dim overflow for patch_size={patch_size}"))?;
        let total_patch_elems = grid
            .checked_mul(grid)
            .and_then(|v| v.checked_mul(patch_dim))
            .ok_or_else(|| anyhow!("vision patches len overflow ({grid}x{grid}x{patch_dim})"))?;
        let total_patch_bytes = total_patch_elems
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| anyhow!("vision patches byte size overflow ({total_patch_elems})"))?;
        ensure!(
            total_patch_bytes <= isize::MAX as usize,
            "vision patches byte size {total_patch_bytes} exceeds maximum allocation"
        );
        let patches: Vec<f32> = (0..total_patch_elems)
            .map(|i| det_val(i as u64 ^ 0x7777_0001, 0.8))
            .collect();

        let out = vision.encode(&ctx, &patches, grid, grid)?;
        let out_f32 = out.to_f32()?;
        let mut norm_sq = 0.0f64;
        let mut checksum = 0.0f64;
        for (i, &v) in out_f32.iter().enumerate() {
            let d = f64::from(v);
            norm_sq += d * d;
            checksum += d * ((i % 17) as f64 - 8.0);
        }
        println!(
            "loaded {} ({}x{} grid, {} layers) in {:.2}s; warmup output len={} l2={:.4} checksum={:.4}",
            mmproj.display(),
            grid,
            grid,
            vision.cfg.n_layer,
            load_s,
            out_f32.len(),
            norm_sq.sqrt(),
            checksum,
        );
        for r in 0..runs {
            let ts = Instant::now();
            let _ = vision.encode(&ctx, &patches, grid, grid)?;
            println!("run {r}: encode {}x{} in {:.3}s", grid, grid, ts.elapsed().as_secs_f64());
        }
        Ok(())
    }
}
