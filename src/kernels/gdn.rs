//! Gated DeltaNet recurrence, causal depthwise conv1d, and gated RMSNorm.

use anyhow::{Result, ensure};

use crate::kernels::{Pos, u32_bytes};
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion, Param};
use crate::tensor::{DType, Tensor};

#[cfg(target_os = "linux")]
type BufferBinding<'a> = (&'a crate::metal::GpuBuffer, usize);

/// Compiled GDN key/value head dimension.
pub const GDN_HEAD_DIM: usize = 128;

/// Prefill conv1d tile width; must match `CONV_TILE` in gdn.metal.
pub const CONV1D_PREFILL_TILE: usize = 64;

const SOURCE: &str = "";

/// Recurrent state is F32 because rounding compounds across tokens.
pub const GDN_STATE_DTYPE: DType = DType::F32;

/// Activation applied to the output gate `z` inside the gated RMSNorm.
/// Qwen3.5 uses SiLU; Qwen3.8-Flash-Next sets `output_gate_type = "sigmoid"`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GdnGate {
    Silu = 0,
    Sigmoid = 1,
}

#[cfg(target_os = "linux")]
pub(crate) fn old_gdn_step() -> bool {
    static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OLD.get_or_init(|| std::env::var_os("LILY_GDN_STEP").is_some_and(|v| v == "old"))
}

#[allow(clippy::too_many_arguments)]
pub fn gdn_step_gated_fused(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv: &Tensor,
    a: &Tensor,
    b: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    state: &Tensor,
    z: &Tensor,
    norm_w: &Tensor,
    out: &Tensor,
    scale: f32,
    num_k_heads: usize,
    eps: f32,
    gate_act: GdnGate,
) -> Result<()> {
    let num_heads = a.numel();
    let dim = GDN_HEAD_DIM;
    ensure!(
        num_heads > 0 && num_k_heads > 0 && num_heads.is_multiple_of(num_k_heads),
        "v-heads {num_heads} not a multiple of k-heads {num_k_heads}"
    );
    ensure!(a.dtype() == DType::BF16, "a must be BF16 [H]");
    ensure!(b.numel() == num_heads && b.dtype() == DType::BF16, "b must be BF16 [H]");
    ensure!(
        dt_bias.numel() == num_heads && dt_bias.dtype() == DType::BF16,
        "dt_bias must be BF16 [H]"
    );
    ensure!(
        a_log.numel() == num_heads && a_log.dtype() == DType::F32,
        "a_log must be F32 [H]"
    );
    let k_part = num_k_heads * dim;
    let part = num_heads * dim;
    ensure!(qkv.numel() == 2 * k_part + part, "bad fused qkv size");
    ensure!(qkv.dtype() == DType::BF16, "qkv must be BF16");
    ensure!(state.numel() == num_heads * dim * dim, "bad state size");
    ensure!(state.dtype() == DType::F32, "GDN state must be F32");
    ensure!(z.numel() == part && z.dtype() == DType::BF16, "z must be BF16 [H, dim]");
    ensure!(
        norm_w.numel() == dim && norm_w.dtype() == DType::F32,
        "norm_w must be F32 [dim]"
    );
    ensure!(out.numel() == part && out.dtype() == DType::BF16, "bad output size");
    #[cfg(target_os = "linux")]
    if !old_gdn_step() {
        let vpk = num_heads / num_k_heads;
        let elem = qkv.dtype().size();
        let (qkv_buf, qkv_off) = qkv.binding();
        if ctx.max_workgroup_invocations() >= 512 {
            let pipeline =
                ctx.pipeline("gdn_step_gated_coalesced", SOURCE, MslVersion::V3_1)?;
            return pass.dispatch_at(
                &pipeline,
                &[
                    (qkv_buf, qkv_off),
                    (qkv_buf, qkv_off + k_part * elem),
                    (qkv_buf, qkv_off + 2 * k_part * elem),
                    a.binding(),
                    b.binding(),
                    a_log.binding(),
                    dt_bias.binding(),
                    state.binding(),
                    z.binding(),
                    norm_w.binding(),
                    out.binding(),
                ],
                &[
                    &scale.to_ne_bytes(),
                    &u32_bytes(vpk),
                    &eps.to_ne_bytes(),
                    &u32_bytes(gate_act as usize),
                ],
                Grid::Threadgroups {
                    groups: (num_heads, 1, 1),
                    threadgroup: (512, 1, 1),
                },
            );
        }
        let pipeline = ctx.pipeline("gdn_step_regscan", SOURCE, MslVersion::V3_1)?;
        pass.dispatch_at(
            &pipeline,
            &[
                (qkv_buf, qkv_off),
                (qkv_buf, qkv_off + k_part * elem),
                (qkv_buf, qkv_off + 2 * k_part * elem),
                a.binding(),
                b.binding(),
                a_log.binding(),
                dt_bias.binding(),
                state.binding(),
                out.binding(),
            ],
            &[&scale.to_ne_bytes(), &u32_bytes(vpk)],
            Grid::Threadgroups {
                groups: (num_heads, dim / 16, 1),
                threadgroup: (dim, 1, 1),
            },
        )?;
        pass.level_barrier(&[out])?;
        return gated_rmsnorm(ctx, pass, out, z, norm_w, out, eps, gate_act);
    }
    gdn_step_gated_named(
        ctx,
        pass,
        "gdn_step_gated",
        qkv,
        a,
        b,
        a_log,
        dt_bias,
        state,
        z,
        norm_w,
        out,
        scale,
        num_k_heads,
        eps,
        gate_act,
    )
}

/// Fused single-token `conv1d_step` (KD = 4) + coalesced GDN decode step +
/// gated RMSNorm on Linux Vulkan (`vpk == 2`, `max_workgroup_invocations >= 1024`).
/// Shifts `conv_window` in place with zero inter-WG races (one WG per key head
/// owns both of its value heads). Returns `Ok(false)` when unsupported so the
/// caller falls back to `conv1d_step` + `gdn_step_gated_fused`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gdn_step_conv_gated_fused(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv_in: &Tensor,
    conv_window: &Tensor,
    conv_w: &Tensor,
    a: &Tensor,
    b: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    state: &Tensor,
    z: &Tensor,
    norm_w: &Tensor,
    out: &Tensor,
    scale: f32,
    num_k_heads: usize,
    eps: f32,
    gate_act: GdnGate,
) -> Result<bool> {
    if old_gdn_step() || ctx.max_workgroup_invocations() < 1024 {
        return Ok(false);
    }
    let num_heads = a.numel();
    let dim = GDN_HEAD_DIM;
    if num_heads == 0 || num_k_heads == 0 || num_heads != 2 * num_k_heads {
        return Ok(false);
    }
    let c = (2 * num_k_heads + num_heads) * dim;
    if conv_w.numel() != 4 * c || conv_window.numel() != 3 * c {
        return Ok(false);
    }
    for t in [qkv_in, conv_window, conv_w, a, b, dt_bias, z, out] {
        if t.dtype() != DType::BF16 {
            return Ok(false);
        }
    }
    ensure!(qkv_in.numel() == c, "bad fused qkv size");
    ensure!(b.numel() == num_heads, "b must be BF16 [H]");
    ensure!(dt_bias.numel() == num_heads, "dt_bias must be BF16 [H]");
    ensure!(
        a_log.numel() == num_heads && a_log.dtype() == DType::F32,
        "a_log must be F32 [H]"
    );
    ensure!(
        state.numel() == num_heads * dim * dim && state.dtype() == DType::F32,
        "bad state"
    );
    ensure!(z.numel() == num_heads * dim, "z must be BF16 [H, dim]");
    ensure!(
        norm_w.numel() == dim && norm_w.dtype() == DType::F32,
        "norm_w must be F32 [dim]"
    );
    ensure!(out.numel() == num_heads * dim, "bad output size");
    let pipeline =
        ctx.pipeline("gdn_step_conv_gated_coalesced", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            qkv_in.binding(),
            conv_window.binding(),
            conv_w.binding(),
            a.binding(),
            b.binding(),
            a_log.binding(),
            dt_bias.binding(),
            state.binding(),
            z.binding(),
            norm_w.binding(),
            out.binding(),
        ],
        &[
            &scale.to_ne_bytes(),
            &u32_bytes(num_heads),
            &eps.to_ne_bytes(),
            &u32_bytes(gate_act as usize),
        ],
        Grid::Threadgroups { groups: (num_k_heads, 1, 1), threadgroup: (1024, 1, 1) },
    )?;
    Ok(true)
}

/// Whether [`gdn_step_gated_coalesced_fast`] can run for the given tensors and
/// head counts without failing preconditions after an earlier in-place conv
/// window shift.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gdn_step_gated_coalesced_fast_supported(
    ctx: &MetalContext,
    qkv_conv: &Tensor,
    a: &Tensor,
    b: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    state: &Tensor,
    z: &Tensor,
    norm_w: &Tensor,
    out: &Tensor,
    num_k_heads: usize,
) -> bool {
    if old_gdn_step() || ctx.max_workgroup_invocations() < 512 {
        return false;
    }
    let num_heads = a.numel();
    let dim = GDN_HEAD_DIM;
    if num_heads == 0 || num_k_heads == 0 || !num_heads.is_multiple_of(num_k_heads) {
        return false;
    }
    let c = (2 * num_k_heads + num_heads) * dim;
    [qkv_conv, a, b, dt_bias, z, out].iter().all(|t| t.dtype() == DType::BF16)
        && qkv_conv.numel() == c
        && b.numel() == num_heads
        && dt_bias.numel() == num_heads
        && a_log.numel() == num_heads
        && a_log.dtype() == DType::F32
        && state.numel() == num_heads * dim * dim
        && state.dtype() == DType::F32
        && z.numel() == num_heads * dim
        && norm_w.numel() == dim
        && norm_w.dtype() == DType::F32
        && out.numel() == num_heads * dim
}

/// Coalesced single-pass GDN decode step + fused gated RMSNorm for pre-convolved
/// QKV (`qkv_conv`, written by `gemv_q8_r1_i8_bf16_conv4`): launches
/// `(num_heads, 1, 1)` workgroups of 512 threads (2x the cores of
/// [`gdn_step_conv_gated_fused`]).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gdn_step_gated_coalesced_fast(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv_conv: &Tensor,
    a: &Tensor,
    b: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    state: &Tensor,
    z: &Tensor,
    norm_w: &Tensor,
    out: &Tensor,
    scale: f32,
    num_k_heads: usize,
    eps: f32,
    gate_act: GdnGate,
) -> Result<bool> {
    if old_gdn_step() || ctx.max_workgroup_invocations() < 512 {
        return Ok(false);
    }
    let num_heads = a.numel();
    let dim = GDN_HEAD_DIM;
    if num_heads == 0 || num_k_heads == 0 || !num_heads.is_multiple_of(num_k_heads) {
        return Ok(false);
    }
    let vpk = num_heads / num_k_heads;
    let c = (2 * num_k_heads + num_heads) * dim;
    for t in [qkv_conv, a, b, dt_bias, z, out] {
        if t.dtype() != DType::BF16 {
            return Ok(false);
        }
    }
    ensure!(qkv_conv.numel() == c, "bad fused qkv_conv size");
    ensure!(b.numel() == num_heads, "b must be BF16 [H]");
    ensure!(dt_bias.numel() == num_heads, "dt_bias must be BF16 [H]");
    ensure!(
        a_log.numel() == num_heads && a_log.dtype() == DType::F32,
        "a_log must be F32 [H]"
    );
    ensure!(
        state.numel() == num_heads * dim * dim && state.dtype() == DType::F32,
        "bad state"
    );
    ensure!(z.numel() == num_heads * dim, "z must be BF16 [H, dim]");
    ensure!(
        norm_w.numel() == dim && norm_w.dtype() == DType::F32,
        "norm_w must be F32 [dim]"
    );
    ensure!(out.numel() == num_heads * dim, "bad output size");
    let pipeline =
        ctx.pipeline("gdn_step_gated_coalesced_fast", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            qkv_conv.binding(),
            a.binding(),
            b.binding(),
            a_log.binding(),
            dt_bias.binding(),
            state.binding(),
            z.binding(),
            norm_w.binding(),
            out.binding(),
        ],
        &[
            &scale.to_ne_bytes(),
            &u32_bytes(vpk),
            &eps.to_ne_bytes(),
            &u32_bytes(gate_act as usize),
            &u32_bytes(num_k_heads),
        ],
        Grid::Threadgroups { groups: (num_heads, 1, 1), threadgroup: (512, 1, 1) },
    )?;
    Ok(true)
}

/// Maximum verify width supported by [`gdn_verify_conv_gated_fused`].
/// Rows are processed in 16-row tiles inside the threadgroup so wide verify
/// windows reuse the exact same shared memory footprint as `M <= 16`.
#[cfg(target_os = "linux")]
pub const GDN_VERIFY_MAX_ROWS: usize = 256;

/// How [`gdn_verify_conv_gated_fused`] captures recurrent state for
/// speculative rollback.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
pub enum GdnVerifyRollback<'a> {
    /// No rollback state captured (prefill or `M == 1`).
    None,
    /// Write the FP32 state after each of the first `mid.shape()[0]` rows.
    Mid(&'a Tensor),
    /// Save only the pre-verify FP32 state (`[H, 128, 128]`) and per-row FP32
    /// `(decay, beta)` gates (`[M, 2, H]`); partial acceptance replays the
    /// accepted prefix via [`gdn_rollback_replay_batched`].
    Replay { state_before: &'a Tensor, gates_out: &'a Tensor },
    /// Deferred state commit: leave the live `state` untouched during verify
    /// and record only compact per-step `(k_norm, v_conv)` BF16 rows
    /// (`[M, 2 * H, 128]`, contiguous `[k, v]` per `(tr, h)`) and FP32
    /// `(decay, beta, inv_k)` gates (`[M, 3, H]`). Replay the accepted prefix
    /// (`keep` rows) into `state` via [`gdn_deferred_commit_batched`].
    Deferred { kv_out: &'a Tensor, gates_out: &'a Tensor },
}

/// Whether verify passes save only the pre-verify GDN state and scalar gates
/// (`state_before` + `gdn_gates`) and replay the accepted prefix on partial
/// acceptance, rather than storing `M - 1` full FP32 mid-state checkpoints per
/// GDN layer (`420 MiB` at `d = 7`, `900 MiB` at `d = 15`).
///
/// Requires [`gdn_verify_conv_gated_fused`] (`max_workgroup_invocations >= 512`
/// and `LILY_GDN_VERIFY_FUSED != 0`). Disable with `LILY_GDN_REPLAY=0` for
/// same-binary A/B benchmarks against mid-state checkpoints.
#[cfg(target_os = "linux")]
pub fn gdn_replay_enabled(ctx: &MetalContext) -> bool {
    ctx.max_workgroup_invocations() >= 512
        && !std::env::var_os("LILY_GDN_VERIFY_FUSED").is_some_and(|v| v == "0")
        && !std::env::var_os("LILY_GDN_REPLAY").is_some_and(|v| v == "0")
}

/// Whether speculative verify uses deferred GDN state commit (skipping both
/// `state_before` allocation/writes and live `state` writes during verify, and
/// committing only the accepted prefix via [`gdn_deferred_commit_batched`]).
///
/// Enabled by default when [`gdn_replay_enabled`] is true; disable with
/// `LILY_GDN_DEFERRED=0` to fall back to `Replay` for A/B comparison.
#[cfg(target_os = "linux")]
pub fn gdn_deferred_enabled(ctx: &MetalContext) -> bool {
    gdn_replay_enabled(ctx)
        && !std::env::var_os("LILY_GDN_DEFERRED").is_some_and(|v| v == "0")
}

/// Whether [`gdn_verify_conv_gated_fused`] keeps normalized Q/K in FP32 inside
/// the token loop (matching single-token decode) for `(ctx, vpk, decode_precision)`.
/// Shared with [`gdn_rollback_replay_batched`] so replay matches verify bit for bit.
#[cfg(target_os = "linux")]
pub fn gdn_verify_uses_decode_precision(
    ctx: &MetalContext,
    vpk: usize,
    decode_precision: bool,
) -> bool {
    decode_precision
        && vpk == 2
        && ctx.max_workgroup_invocations() >= 1024
        && !old_gdn_step()
}

/// Fused `conv1d_prefill` (KD = 4, double-buffered `win_in -> win_out`) +
/// coalesced multi-token GDN verify scan (`1 <= M <= 16`) with rollback
/// capture (either `M - 1` mid-state snapshots or pre-verify state + scalar
/// gates for prefix replay) + fused gated RMSNorm on Linux Vulkan. With
/// `decode_precision`, match the fused decode step's F32 Q/K normalization
/// on configurations that use it. Prompt prefill retains the BF16 scan.
/// Returns `Ok(false)` when unsupported so the caller falls back to the
/// separate dispatches.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gdn_verify_conv_gated_fused(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv_in: &Tensor,
    win_in: &Tensor,
    win_out: &Tensor,
    conv_w: &Tensor,
    a: &Tensor,
    b: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    state: &Tensor,
    z: &Tensor,
    norm_w: &Tensor,
    out: &Tensor,
    scale: f32,
    num_k_heads: usize,
    rollback: GdnVerifyRollback<'_>,
    conv_in_out: Option<&Tensor>,
    decode_precision: bool,
    eps: f32,
    gate_act: GdnGate,
) -> Result<bool> {
    if ctx.max_workgroup_invocations() < 512
        || std::env::var_os("LILY_GDN_VERIFY_FUSED").is_some_and(|v| v == "0")
    {
        return Ok(false);
    }
    let num_heads = a_log.numel();
    let dim = GDN_HEAD_DIM;
    if num_heads == 0
        || num_k_heads == 0
        || !num_heads.is_multiple_of(num_k_heads)
        || !a.numel().is_multiple_of(num_heads)
    {
        return Ok(false);
    }
    let m = a.numel() / num_heads;
    if m == 0 || m > GDN_VERIFY_MAX_ROWS {
        return Ok(false);
    }
    let c = (2 * num_k_heads + num_heads) * dim;
    if conv_w.numel() != 4 * c || win_in.numel() != 3 * c || win_out.numel() != 3 * c {
        return Ok(false);
    }
    let (in_buf, in_off) = win_in.binding();
    let (out_buf, out_off) = win_out.binding();
    if std::ptr::eq(in_buf, out_buf) && in_off == out_off {
        return Ok(false);
    }
    for t in [qkv_in, win_in, win_out, conv_w, a, b, dt_bias, z, out] {
        if t.dtype() != DType::BF16 {
            return Ok(false);
        }
    }
    let vpk = num_heads / num_k_heads;
    ensure!(qkv_in.numel() == m * c, "bad qkv_in size");
    ensure!(b.numel() == m * num_heads, "b not [M, H]");
    ensure!(dt_bias.numel() == num_heads, "dt_bias not [H]");
    ensure!(a_log.dtype() == DType::F32, "a_log must be F32");
    ensure!(
        state.numel() == num_heads * dim * dim && state.dtype() == DType::F32,
        "bad state"
    );
    ensure!(z.numel() == m * num_heads * dim, "z not [M, H, dim]");
    ensure!(
        norm_w.numel() == dim && norm_w.dtype() == DType::F32,
        "norm_w not F32 [dim]"
    );
    ensure!(out.numel() == m * num_heads * dim, "out not [M, H, dim]");
    let mut gate_flags = match conv_in_out {
        Some(dst) => {
            ensure!(
                dst.dtype() == DType::BF16 && dst.numel() == m * c,
                "bad conv_in_out"
            );
            (gate_act as usize) | 0x10000
        }
        None => gate_act as usize,
    };
    let (mid_or_before, gates_out, mid_count) = match rollback {
        GdnVerifyRollback::None => (state, a_log, 0usize),
        GdnVerifyRollback::Mid(t) => {
            ensure!(
                t.dtype() == DType::F32
                    && t.shape().len() == 4
                    && t.shape()[1..] == [num_heads, dim, dim]
                    && t.shape()[0] <= m,
                "bad mid state tensor"
            );
            (t, a_log, t.shape()[0])
        }
        GdnVerifyRollback::Replay { state_before, gates_out } => {
            ensure!(
                state_before.dtype() == DType::F32
                    && state_before.numel() == num_heads * dim * dim,
                "bad state_before tensor"
            );
            ensure!(
                gates_out.dtype() == DType::F32
                    && gates_out.numel() >= m * 2 * num_heads,
                "bad gates_out tensor"
            );
            gate_flags |= 0x20000;
            (state_before, gates_out, 0usize)
        }
        GdnVerifyRollback::Deferred { kv_out, gates_out } => {
            ensure!(
                kv_out.dtype() == DType::BF16
                    && kv_out.numel() >= m * 2 * num_heads * dim,
                "bad deferred kv_out tensor"
            );
            ensure!(
                gates_out.dtype() == DType::F32
                    && gates_out.numel() >= m * 3 * num_heads,
                "bad deferred gates_out tensor"
            );
            gate_flags |= 0x40000;
            (kv_out, gates_out, 0usize)
        }
    };
    static GDN_PACKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let packed = *GDN_PACKED
        .get_or_init(|| std::env::var_os("LILY_GDN_PACKED").is_none_or(|v| v != "0"));
    let kernel = if gdn_verify_uses_decode_precision(ctx, vpk, decode_precision) {
        if packed {
            "gdn_verify_conv_gated_decode_packed"
        } else {
            "gdn_verify_conv_gated_decode"
        }
    } else {
        "gdn_verify_conv_gated_coalesced"
    };
    let pipeline = ctx.pipeline(kernel, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            qkv_in.binding(),
            win_in.binding(),
            win_out.binding(),
            conv_w.binding(),
            a.binding(),
            b.binding(),
            a_log.binding(),
            dt_bias.binding(),
            state.binding(),
            z.binding(),
            norm_w.binding(),
            out.binding(),
            mid_or_before.binding(),
            conv_in_out.unwrap_or(qkv_in).binding(),
            gates_out.binding(),
        ],
        &[
            &scale.to_ne_bytes(),
            &u32_bytes(m),
            &u32_bytes(num_heads),
            &u32_bytes(vpk),
            &u32_bytes(mid_count),
            &eps.to_ne_bytes(),
            &u32_bytes(gate_flags),
        ],
        Grid::Threadgroups { groups: (num_heads, 1, 1), threadgroup: (512, 1, 1) },
    )?;
    Ok(true)
}

/// Replays the accepted GDN verify prefix (`keep` of `m` rows, `1 <= keep < m`)
/// across `layers` GDN layers in a single dispatch from each layer's saved
/// pre-verify state, pre-verify conv window, raw verify QKV inputs, conv
/// weights, and saved FP32 `(decay, beta)` gates.
///
/// `ptrs` holds `6 * layers` little-endian `u64` device addresses (stored in a
/// `U32` tensor of `>= 12 * layers` elements): for each layer,
/// `[state_in, state_out, win_in, conv_in, conv_w, gates]`.
///
/// When `keep >= m` (full acceptance), every threadgroup exits immediately
/// without touching state memory. Bit-exact with the mid-state checkpoint of
/// [`gdn_verify_conv_gated_fused`] for the same `decode_precision`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gdn_rollback_replay_batched<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ptrs: &Tensor,
    layers: usize,
    m: usize,
    num_heads: usize,
    num_k_heads: usize,
    keep: impl Into<Pos<'t>>,
    decode_precision: bool,
) -> Result<()> {
    if layers == 0 || m <= 1 {
        return Ok(());
    }
    let keep = keep.into();
    ensure!(m <= 16, "gdn_rollback_replay_batched supports m <= 16, got {m}");
    ensure!(
        num_heads > 0 && num_k_heads > 0 && num_heads.is_multiple_of(num_k_heads),
        "bad GDN head counts H={num_heads} HK={num_k_heads}"
    );
    ensure!(
        ptrs.dtype() == DType::U32 && ptrs.numel() >= layers * 12,
        "gdn_rollback_replay_batched ptrs too small"
    );
    let vpk = num_heads / num_k_heads;
    let use_decode = gdn_verify_uses_decode_precision(ctx, vpk, decode_precision);
    let pipeline =
        ctx.pipeline("gdn_rollback_replay_batched", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[ptrs.binding()],
        &[
            Param::U32(m as u32),
            Param::U32(num_heads as u32),
            Param::U32(vpk as u32),
            keep.param(),
            Param::U32(u32::from(use_decode)),
        ],
        Grid::Threadgroups { groups: (num_heads, layers, 1), threadgroup: (512, 1, 1) },
    )
}

/// Replays `keep` verified rows (`0 <= keep <= m`, clamped to `m`) recorded by
/// [`gdn_verify_conv_gated_fused`] with [`GdnVerifyRollback::Deferred`] across
/// `layers` GDN layers in a single dispatch, updating each layer's live FP32
/// state in place.
///
/// `ptrs` holds `3 * layers` little-endian `u64` device addresses (stored in a
/// `U32` tensor of `>= 6 * layers` elements): for each layer,
/// `[state, kv_rows, gates]`.
///
/// When `keep == 0`, every threadgroup exits immediately without touching
/// state memory. Bit-exact with the eager per-row state of
/// [`gdn_verify_conv_gated_fused`] for both `decode_precision` settings.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gdn_deferred_commit_batched<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ptrs: &Tensor,
    layers: usize,
    m: usize,
    num_heads: usize,
    keep: impl Into<Pos<'t>>,
) -> Result<()> {
    if layers == 0 || m == 0 {
        return Ok(());
    }
    let keep = keep.into();
    ensure!(num_heads > 0, "bad GDN head count H={num_heads}");
    ensure!(
        ptrs.dtype() == DType::U32 && ptrs.numel() >= layers * 6,
        "gdn_deferred_commit_batched ptrs too small"
    );
    let pipeline =
        ctx.pipeline("gdn_deferred_commit_batched", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[ptrs.binding()],
        &[Param::U32(m as u32), Param::U32(num_heads as u32), keep.param()],
        Grid::Threadgroups { groups: (num_heads, layers, 1), threadgroup: (512, 1, 1) },
    )
}

/// [`gdn_step_gated_fused`] through the kernel `name` (a variant with the
/// shipped kernel's bindings and grid, for the timing harness).
#[allow(clippy::too_many_arguments)]
pub fn gdn_step_gated_named(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    name: &'static str,
    qkv: &Tensor,
    a: &Tensor,
    b: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    state: &Tensor,
    z: &Tensor,
    norm_w: &Tensor,
    out: &Tensor,
    scale: f32,
    num_k_heads: usize,
    eps: f32,
    gate_act: GdnGate,
) -> Result<()> {
    let num_heads = a.numel();
    let dim = GDN_HEAD_DIM;
    let vpk = num_heads / num_k_heads;
    let k_part = num_k_heads * dim;
    let elem = qkv.dtype().size();
    let (qkv_buf, qkv_off) = qkv.binding();
    let pipeline = ctx.pipeline(name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            (qkv_buf, qkv_off),
            (qkv_buf, qkv_off + k_part * elem),
            (qkv_buf, qkv_off + 2 * k_part * elem),
            a.binding(),
            b.binding(),
            a_log.binding(),
            dt_bias.binding(),
            state.binding(),
            z.binding(),
            norm_w.binding(),
            out.binding(),
        ],
        &[
            &scale.to_ne_bytes(),
            &u32_bytes(vpk),
            &eps.to_ne_bytes(),
            &u32_bytes(gate_act as usize),
        ],
        Grid::Threadgroups { groups: (num_heads, 1, 1), threadgroup: (dim, 1, 1) },
    )
}

/// Staging for normalized q/k rows and precomputed gates.
pub struct GdnRegscanStaging<'a> {
    /// BF16 `[M, 2*HK*128]` normalized q then k rows.
    pub qk_norm: &'a Tensor,
    /// F32 `[M, H]` decay gates.
    pub decay: &'a Tensor,
    /// F32 `[M, H]` sigmoid(b) gates.
    pub beta: &'a Tensor,
    /// The chunked scan's staging; without it every prefill takes the
    /// token-serial scan.
    pub chunk: Option<GdnChunkStaging<'a>>,
}

/// Tokens per chunk of the chunked prefill scan (`GDN_CHUNK` in gdn.metal).
pub const GDN_CHUNK: usize = 64;
/// State columns per `gdn_chunk_scan` threadgroup (`GDN_CHUNK_NB`).
pub const GDN_CHUNK_NB: usize = 16;
/// Rows from which a prefill takes the chunked scan; shorter batches (the
/// verify passes) stay on the token-serial scan.
pub const GDN_CHUNK_MIN_ROWS: usize = 128;

/// Per-chunk WY staging the chunked scan writes in its first pass and reads
/// in its second: [`gdn_chunk_staging_shapes`] gives the tensors' shapes.
pub struct GdnChunkStaging<'a> {
    /// BF16 `[M, H, 128]` staging: holds `W = T diag(beta exp(G)) K` in legacy
    /// `2pass`/`nm` modes, or lower-triangular `T_w [M/64, H, 64, 64]` in the
    /// first half in the default `_tw` reordered-`WS` path.
    pub w: &'a Tensor,
    /// BF16 `[M, H, 128]` U = T diag(beta) V.
    pub u: &'a Tensor,
    /// BF16 `[M, H, 64]` causal, decayed Q K^T within the chunk.
    pub p: &'a Tensor,
    /// F32 `[M, H]` cumulative log-decay within the chunk.
    pub g: &'a Tensor,
}

/// Shapes and dtypes of the chunk staging tensors (`w`, `u`, `p`, `g`) for
/// `m` rows and `num_heads` value heads.
pub fn gdn_chunk_staging_shapes(
    m: usize,
    num_heads: usize,
) -> [(Vec<usize>, DType); 4] {
    [
        (vec![m, num_heads, GDN_HEAD_DIM], DType::BF16),
        (vec![m, num_heads, GDN_HEAD_DIM], DType::BF16),
        (vec![m, num_heads, GDN_CHUNK], DType::BF16),
        (vec![m, num_heads], DType::F32),
    ]
}

/// L2-normalizes q/k into BF16 `[M, 2*HK*128]`; q is pre-scaled.
#[allow(clippy::too_many_arguments)]
fn gdn_qk_l2norm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv: &Tensor,
    qk_norm: &Tensor,
    scale: f32,
    num_k_heads: usize,
    num_heads: usize,
) -> Result<()> {
    let dim = GDN_HEAD_DIM;
    ensure!(
        num_k_heads > 0 && num_heads > 0 && num_heads.is_multiple_of(num_k_heads),
        "v-heads {num_heads} not a positive multiple of k-heads {num_k_heads}"
    );
    ensure!(qkv.dtype() == DType::BF16, "qkv must be BF16");
    let row_size = (2 * num_k_heads + num_heads) * dim;
    ensure!(qkv.numel().is_multiple_of(row_size), "qkv not [M, (2*HK+H)*{dim}]");
    let m = qkv.numel() / row_size;
    ensure!(m > 0, "qkv must contain at least one row");
    ensure!(
        qk_norm.numel() == m * 2 * num_k_heads * dim && qk_norm.dtype() == DType::BF16,
        "qk_norm must be BF16 [M, 2*HK*{dim}]"
    );

    let pipeline = ctx.pipeline("gdn_qk_l2norm", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[qkv.binding(), qk_norm.binding()],
        &[&scale.to_ne_bytes(), &u32_bytes(num_k_heads), &u32_bytes(num_heads)],
        Grid::Threads {
            grid: (32, num_k_heads, m),
            threadgroup: (32, 4.min(num_k_heads), 1),
        },
    )
}

/// Computes F32 decay and beta gates from BF16 `[M, H]` inputs.
#[allow(clippy::too_many_arguments)]
fn gdn_gates(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    a: &Tensor,
    b: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    decay: &Tensor,
    beta: &Tensor,
) -> Result<()> {
    let num_heads = a_log.numel();
    ensure!(num_heads > 0, "a_log must contain at least one head");
    ensure!(a.dtype() == DType::BF16, "a must be BF16");
    ensure!(b.dtype() == DType::BF16, "b must be BF16");
    ensure!(a_log.dtype() == DType::F32, "a_log must be F32");
    ensure!(dt_bias.dtype() == DType::BF16, "dt_bias must be BF16");
    ensure!(a.numel().is_multiple_of(num_heads), "a not [M, H]");
    let n = a.numel();
    ensure!(n > 0, "a must contain at least one row");
    ensure!(b.numel() == n, "b not [M, H]");
    ensure!(dt_bias.numel() == num_heads, "dt_bias not [H]");
    ensure!(
        decay.numel() == n && decay.dtype() == DType::F32,
        "decay must be F32 [M, H]"
    );
    ensure!(beta.numel() == n && beta.dtype() == DType::F32, "beta must be F32 [M, H]");

    let pipeline = ctx.pipeline("gdn_gates", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            a.binding(),
            b.binding(),
            a_log.binding(),
            dt_bias.binding(),
            decay.binding(),
            beta.binding(),
        ],
        &[&u32_bytes(num_heads)],
        Grid::Threads { grid: (n, 1, 1), threadgroup: (256.min(n), 1, 1) },
    )
}

/// Scans `[q | k | v]` rows serially with F32 state held in registers.
#[allow(clippy::too_many_arguments)]
pub fn gdn_prefill(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv: &Tensor,
    a: &Tensor,
    b: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    staging: &GdnRegscanStaging<'_>,
    state: &Tensor,
    out: &Tensor,
    scale: f32,
    num_k_heads: usize,
) -> Result<()> {
    gdn_prefill_mid(
        ctx,
        pass,
        qkv,
        a,
        b,
        a_log,
        dt_bias,
        staging,
        state,
        out,
        scale,
        num_k_heads,
        None,
    )
}

/// [`gdn_prefill`] that also records the running state after each of the
/// first `mid.shape()[0]` tokens into `mid` (F32 `[count, H, 128, 128]`), for
/// rolling back a speculative batch to an accepted prefix.
#[allow(clippy::too_many_arguments)]
pub fn gdn_prefill_mid(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv: &Tensor,
    a: &Tensor,
    b: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    staging: &GdnRegscanStaging<'_>,
    state: &Tensor,
    out: &Tensor,
    scale: f32,
    num_k_heads: usize,
    mid: Option<&Tensor>,
) -> Result<()> {
    // `LILY_GDN_SCAN_KERNEL` names an alternative scan (timing experiments):
    // a token-serial kernel by name, or `gdn_chunk` for the chunked scan.
    static FORCED: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let forced = FORCED.get_or_init(|| std::env::var("LILY_GDN_SCAN_KERNEL").ok());
    let m = a.numel() / a_log.numel().max(1);
    let default = if mid.is_none()
        && staging.chunk.is_some()
        && m >= GDN_CHUNK_MIN_ROWS
        && ctx.matrix_units()
    {
        GDN_CHUNK_SCAN
    } else {
        serial_scan(ctx, m)
    };
    let scan_name = forced.as_deref().unwrap_or(default);
    gdn_prefill_scan_named(
        ctx,
        pass,
        qkv,
        a,
        b,
        a_log,
        dt_bias,
        staging,
        state,
        out,
        scale,
        num_k_heads,
        mid,
        scan_name,
    )
}

/// The token-serial prefill scan kernel.
const GDN_SCAN_KERNEL: &str = "gdn_prefill_regscan";
#[cfg(target_os = "linux")]
const GDN_VERIFY_KERNEL: &str = "gdn_verify_regscan";

/// Select the fused verify shader for short runs, including a chunk's
/// tail. Explicit shader names must still run the requested kernel so a
/// timing or carry check never compares two different implementations.
fn serial_scan(_ctx: &MetalContext, _rows: usize) -> &'static str {
    #[cfg(target_os = "linux")]
    if (1..=16).contains(&_rows)
        && _ctx.max_workgroup_invocations() >= 128
        && std::env::var_os("LILY_GDN_VERIFY_FUSED").is_none_or(|v| v != "0")
    {
        return GDN_VERIFY_KERNEL;
    }
    GDN_SCAN_KERNEL
}

/// The name that selects the default chunked scan (C=64 4-block masked
/// Neumann + reordered WS on Linux Vulkan with matrix units; legacy 2-pass
/// otherwise).
pub const GDN_CHUNK_SCAN: &str = "gdn_chunk";
/// The legacy 2-pass C=64 chunked scan (`gdn_chunk_wy` + `gdn_chunk_scan`),
/// kept for interleaved A/B comparisons.
pub const GDN_CHUNK_2PASS: &str = "gdn_chunk_2pass";
/// C=64 4-block masked Neumann WY + upper-triangle skip + double-buffered scan.
pub const GDN_CHUNK_NM: &str = "gdn_chunk_nm";
/// C=64 4-block masked Neumann WY + reordered WS (`T_w * (K * S_0)`).
pub const GDN_CHUNK_TW: &str = "gdn_chunk_tw";

fn is_chunk_scan_name(name: &str) -> bool {
    matches!(name, GDN_CHUNK_SCAN | GDN_CHUNK_2PASS | GDN_CHUNK_NM | GDN_CHUNK_TW)
}

/// [`gdn_prefill_mid`] through the scan kernel given by name (the shipped
/// scan takes four value columns per simdgroup; `_c1` / `_c2` are the
/// one- and two-column instantiations).
#[allow(clippy::too_many_arguments)]
pub fn gdn_prefill_scan_named(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv: &Tensor,
    a: &Tensor,
    b: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    staging: &GdnRegscanStaging<'_>,
    state: &Tensor,
    out: &Tensor,
    scale: f32,
    num_k_heads: usize,
    mid: Option<&Tensor>,
    scan_name: &str,
) -> Result<()> {
    let num_heads = a_log.numel();
    let dim = GDN_HEAD_DIM;
    ensure!(num_heads > 0, "a_log must contain at least one head");
    ensure!(
        num_k_heads > 0 && num_heads.is_multiple_of(num_k_heads),
        "v-heads {num_heads} not a multiple of k-heads {num_k_heads}"
    );
    let vpk = num_heads / num_k_heads;
    ensure!(qkv.dtype() == DType::BF16, "qkv must be BF16");
    ensure!(a.dtype() == DType::BF16, "a must be BF16");
    ensure!(b.dtype() == DType::BF16, "b must be BF16");
    ensure!(a_log.dtype() == DType::F32, "a_log must be F32");
    ensure!(dt_bias.dtype() == DType::BF16, "dt_bias must be BF16");
    ensure!(out.dtype() == DType::BF16, "out must be BF16");
    ensure!(dt_bias.numel() == num_heads, "dt_bias not [H]");
    ensure!(a.numel().is_multiple_of(num_heads), "a not [M, H]");
    let m = a.numel() / num_heads;
    ensure!(m > 0, "a must contain at least one row");
    ensure!(b.numel() == m * num_heads, "b not [M, H]");
    ensure!(
        qkv.numel() == m * (2 * num_k_heads + num_heads) * dim,
        "qkv not [M, (2*HK+H)*{dim}]"
    );
    ensure!(out.numel() == m * num_heads * dim, "out not [M, H, {dim}]");
    ensure!(state.numel() == num_heads * dim * dim, "state must be [H, {dim}, {dim}]");
    ensure!(state.dtype() == DType::F32, "GDN state must be F32");
    ensure!(
        staging.qk_norm.numel() == m * 2 * num_k_heads * dim
            && staging.qk_norm.dtype() == DType::BF16,
        "qk_norm must be BF16 [M, 2*HK*{dim}]"
    );
    ensure!(
        staging.decay.numel() == m * num_heads && staging.decay.dtype() == DType::F32,
        "decay must be F32 [M, H]"
    );
    ensure!(
        staging.beta.numel() == m * num_heads && staging.beta.dtype() == DType::F32,
        "beta must be F32 [M, H]"
    );

    if is_chunk_scan_name(scan_name) {
        ensure!(mid.is_none(), "the chunked scan records no mid states");
        let chunk = staging.chunk.as_ref().ok_or_else(|| {
            anyhow::anyhow!("the chunked scan needs its chunk staging")
        })?;
        #[cfg(target_os = "linux")]
        let variant: &'static str = match scan_name {
            GDN_CHUNK_2PASS => GDN_CHUNK_2PASS,
            GDN_CHUNK_NM => GDN_CHUNK_NM,
            _ => GDN_CHUNK_TW,
        };
        #[cfg(not(target_os = "linux"))]
        let variant: &'static str = GDN_CHUNK_2PASS;
        // Whole chunks through the tensor kernels; a ragged tail continues
        // from their state through the token-serial scan.
        let m_main = m - m % GDN_CHUNK;
        if m_main == m {
            return gdn_prefill_chunked_with(
                ctx,
                pass,
                qkv,
                a,
                b,
                a_log,
                dt_bias,
                staging,
                chunk,
                state,
                out,
                scale,
                num_k_heads,
                variant,
            );
        }
        let rows = |t: &Tensor, start: usize, len: usize| -> Result<Tensor> {
            let mut shape = t.shape().to_vec();
            let per_row = t.numel() / shape[0];
            shape[0] = len;
            t.view(start * per_row, &shape)
        };
        if m_main > 0 {
            let head = GdnRegscanStaging {
                qk_norm: &rows(staging.qk_norm, 0, m_main)?,
                decay: staging.decay,
                beta: staging.beta,
                chunk: Some(GdnChunkStaging {
                    w: &rows(chunk.w, 0, m_main)?,
                    u: &rows(chunk.u, 0, m_main)?,
                    p: &rows(chunk.p, 0, m_main)?,
                    g: &rows(chunk.g, 0, m_main)?,
                }),
            };
            gdn_prefill_chunked_with(
                ctx,
                pass,
                &rows(qkv, 0, m_main)?,
                &rows(a, 0, m_main)?,
                &rows(b, 0, m_main)?,
                a_log,
                dt_bias,
                &head,
                head.chunk.as_ref().expect("chunk staging"),
                state,
                &rows(out, 0, m_main)?,
                scale,
                num_k_heads,
                variant,
            )?;
            pass.level_barrier(&[state])?;
        }
        let tail_len = m - m_main;
        let tail = GdnRegscanStaging {
            qk_norm: &rows(staging.qk_norm, m_main, tail_len)?,
            decay: &rows(staging.decay, m_main, tail_len)?,
            beta: &rows(staging.beta, m_main, tail_len)?,
            chunk: None,
        };
        return gdn_prefill_scan_named(
            ctx,
            pass,
            &rows(qkv, m_main, tail_len)?,
            &rows(a, m_main, tail_len)?,
            &rows(b, m_main, tail_len)?,
            a_log,
            dt_bias,
            &tail,
            state,
            &rows(out, m_main, tail_len)?,
            scale,
            num_k_heads,
            None,
            serial_scan(ctx, tail_len),
        );
    }
    let mid_count = match mid {
        Some(t) => {
            ensure!(
                t.dtype() == DType::F32
                    && t.shape().len() == 4
                    && t.shape()[1..] == [num_heads, dim, dim],
                "mid states must be F32 [count, H, {dim}, {dim}]"
            );
            ensure!(
                t.shape()[0] <= m,
                "more mid states ({}) than tokens ({m})",
                t.shape()[0]
            );
            t.shape()[0]
        }
        None => 0,
    };

    #[cfg(target_os = "linux")]
    if scan_name == GDN_VERIFY_KERNEL {
        ensure!((1..=16).contains(&m), "fused GDN verify takes 1..=16 rows");
        let scan = ctx.pipeline(GDN_VERIFY_KERNEL, SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &scan,
            &[
                qkv.binding(),
                a.binding(),
                b.binding(),
                a_log.binding(),
                dt_bias.binding(),
                state.binding(),
                out.binding(),
                mid.unwrap_or(state).binding(),
            ],
            &[
                &scale.to_ne_bytes(),
                &u32_bytes(m),
                &u32_bytes(num_heads),
                &u32_bytes(vpk),
                &u32_bytes(mid_count),
            ],
            Grid::Threadgroups {
                groups: (num_heads, dim / 16, 1),
                threadgroup: (32, 4, 1),
            },
        );
    }

    gdn_qk_l2norm(ctx, pass, qkv, staging.qk_norm, scale, num_k_heads, num_heads)?;
    gdn_gates(ctx, pass, a, b, a_log, dt_bias, staging.decay, staging.beta)?;
    // The scan reads the staging the two dispatches above wrote.
    pass.level_barrier(&[staging.qk_norm, staging.decay, staging.beta])?;
    let scan_name: &'static str = if scan_name == GDN_SCAN_KERNEL {
        GDN_SCAN_KERNEL
    } else {
        Box::leak(scan_name.to_string().into_boxed_str())
    };
    // Value columns per simdgroup: the shipped scan takes four, the
    // comparison instantiations carry theirs in the name.
    let cols_per_sg = ["_c16", "_c8", "_c4", "_c2", "_c1"]
        .iter()
        .find(|tag| scan_name.contains(*tag))
        .map_or(4, |tag| tag[2..].parse::<usize>().expect("column tag"));
    let scan = ctx.pipeline(scan_name, SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &scan,
        &[
            qkv.binding(),
            staging.qk_norm.binding(),
            staging.decay.binding(),
            staging.beta.binding(),
            state.binding(),
            out.binding(),
            // Never written when mid_count is 0; the state buffer stands in.
            mid.unwrap_or(state).binding(),
        ],
        &[&u32_bytes(m), &u32_bytes(num_heads), &u32_bytes(vpk), &u32_bytes(mid_count)],
        Grid::Threadgroups {
            groups: (num_heads, dim / (4 * cols_per_sg), 1),
            threadgroup: (32, 4, 1),
        },
    )
}

/// The chunked scan: `gdn_chunk_wy{,3}{,_nm,_tw}` over every (chunk, key
/// head), then `gdn_chunk_scan{,_v2,_tw}` over every (column block, value
/// head) walking the chunks in order.
#[allow(clippy::too_many_arguments)]
fn gdn_prefill_chunked_with(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    qkv: &Tensor,
    a: &Tensor,
    b: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    staging: &GdnRegscanStaging<'_>,
    chunk: &GdnChunkStaging<'_>,
    state: &Tensor,
    out: &Tensor,
    scale: f32,
    num_k_heads: usize,
    variant: &'static str,
) -> Result<()> {
    let num_heads = a_log.numel();
    let dim = GDN_HEAD_DIM;
    let vpk = num_heads / num_k_heads;
    let m = a.numel() / num_heads;
    ensure!(
        m > 0 && m.is_multiple_of(GDN_CHUNK),
        "the chunked scan takes whole chunks of {GDN_CHUNK} rows, got {m}"
    );
    for ((t, name), (shape, dtype)) in
        [(chunk.w, "w"), (chunk.u, "u"), (chunk.p, "p"), (chunk.g, "g")]
            .into_iter()
            .zip(gdn_chunk_staging_shapes(m, num_heads))
    {
        ensure!(
            t.numel() >= shape.iter().product::<usize>() && t.dtype() == dtype,
            "chunk staging {name} must hold {dtype:?} {shape:?}, got {:?} {:?}",
            t.dtype(),
            t.shape()
        );
    }
    ensure!(
        dt_bias.dtype() == DType::BF16
            && a.dtype() == DType::BF16
            && b.dtype() == DType::BF16,
        "a, b and dt_bias must be BF16"
    );
    gdn_qk_l2norm(ctx, pass, qkv, staging.qk_norm, scale, num_k_heads, num_heads)?;
    pass.level_barrier(&[staging.qk_norm])?;
    let (wy_name, wy_threads, scan_name) = match variant {
        GDN_CHUNK_TW => {
            if vpk <= 3 {
                ("gdn_chunk_wy3_tw", 256, "gdn_chunk_scan_tw")
            } else {
                ("gdn_chunk_wy_tw", 128, "gdn_chunk_scan_tw")
            }
        }
        GDN_CHUNK_NM => {
            if vpk <= 3 {
                ("gdn_chunk_wy3_nm", 256, "gdn_chunk_scan_v2")
            } else {
                ("gdn_chunk_wy_nm", 128, "gdn_chunk_scan_v2")
            }
        }
        _ => {
            if vpk <= 3 {
                ("gdn_chunk_wy3", 256, "gdn_chunk_scan")
            } else {
                ("gdn_chunk_wy", 128, "gdn_chunk_scan")
            }
        }
    };
    let wy = ctx.pipeline(wy_name, SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &wy,
        &[
            qkv.binding(),
            staging.qk_norm.binding(),
            a.binding(),
            b.binding(),
            a_log.binding(),
            dt_bias.binding(),
            chunk.w.binding(),
            chunk.u.binding(),
            chunk.p.binding(),
            chunk.g.binding(),
        ],
        &[&u32_bytes(m), &u32_bytes(num_heads), &u32_bytes(vpk)],
        Grid::Threadgroups {
            groups: (m.div_ceil(GDN_CHUNK), num_k_heads, 1),
            threadgroup: (wy_threads, 1, 1),
        },
    )?;
    pass.level_barrier(&[chunk.w, chunk.u, chunk.p, chunk.g])?;
    let scan = ctx.pipeline(scan_name, SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &scan,
        &[
            staging.qk_norm.binding(),
            chunk.w.binding(),
            chunk.u.binding(),
            chunk.p.binding(),
            chunk.g.binding(),
            state.binding(),
            out.binding(),
        ],
        &[&u32_bytes(m), &u32_bytes(num_heads), &u32_bytes(vpk)],
        Grid::Threadgroups {
            groups: (dim / GDN_CHUNK_NB, num_heads, 1),
            threadgroup: (32 * 4, 1, 1),
        },
    )
}

/// Rewinds a conv window to the state after only the first `n` rows of `x`
/// followed `window_in`: `window_out` (`[C, S]`, may not alias `window_in`)
/// gets the last `S` entries of `window_in ++ x[..n]`. `x` is `[M, C]` with
/// `n <= M`; `S` is the window length (GDN: `KD-1`, PLE: `(KD-1)*dilation`).
pub fn conv_window_rollback<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    window_in: &Tensor,
    x: &Tensor,
    window_out: &Tensor,
    n: impl Into<Pos<'t>>,
) -> Result<()> {
    conv_window_rollback_if_lt(ctx, pass, window_in, x, window_out, n, 0)
}

/// Like [`conv_window_rollback`], skipping the write when `skip_n > 0` and the
/// runtime `n >= skip_n` (used when `window_out` already holds the post-verify
/// window for all `skip_n` rows).
pub fn conv_window_rollback_if_lt<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    window_in: &Tensor,
    x: &Tensor,
    window_out: &Tensor,
    n: impl Into<Pos<'t>>,
    skip_n: usize,
) -> Result<()> {
    let n = n.into();
    ensure!(
        window_in.shape().len() == 2 && x.shape().len() == 2,
        "window must be [C, S] and x [M, C]"
    );
    let (c, s) = (window_in.shape()[0], window_in.shape()[1]);
    ensure!(
        window_out.shape() == [c, s],
        "window_out shape {:?} != [{c}, {s}]",
        window_out.shape()
    );
    ensure!(
        x.shape()[1] == c && n.max <= x.shape()[0],
        "x {:?} does not hold {} rows of {c} channels",
        x.shape(),
        n.max
    );
    for t in [window_in, x, window_out] {
        ensure!(t.dtype() == DType::BF16, "conv window rollback expects BF16");
    }
    let (in_buf, in_off) = window_in.binding();
    let (out_buf, out_off) = window_out.binding();
    ensure!(
        !(std::ptr::eq(in_buf, out_buf) && in_off == out_off),
        "window buffers must be distinct"
    );
    #[cfg(target_os = "linux")]
    if c.is_multiple_of(4)
        && x.binding().1.is_multiple_of(4)
        && out_off.is_multiple_of(4)
    {
        let c4 = c / 4;
        let pipeline =
            ctx.pipeline("conv_window_rollback_vec4_bf16", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_with(
            &pipeline,
            &[window_in.binding(), x.binding(), window_out.binding()],
            &[
                Param::U32(c as u32),
                Param::U32(s as u32),
                n.param(),
                Param::U32(skip_n as u32),
            ],
            Grid::Threads { grid: (c4, 1, 1), threadgroup: (256.min(c4), 1, 1) },
        );
    }
    let _ = skip_n;
    let pipeline =
        ctx.pipeline("conv_window_rollback_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_with(
        &pipeline,
        &[window_in.binding(), x.binding(), window_out.binding()],
        &[Param::U32(c as u32), Param::U32(s as u32), n.param()],
        Grid::Threads { grid: (c, 1, 1), threadgroup: (256.min(c), 1, 1) },
    )
}

/// Batched [`conv_window_rollback_if_lt`] across `count` independent layers of
/// identical `(c, s)` whose `(win_in, x, win_out)` 64-bit GPU addresses sit in
/// `ptrs` as `3 * count` little-endian `u64` entries (`U32[6 * count]`).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn conv_window_rollback_batched_if_lt<'t>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    ptrs: &Tensor,
    count: usize,
    c: usize,
    s: usize,
    n: impl Into<Pos<'t>>,
    skip_n: usize,
) -> Result<()> {
    let n = n.into();
    ensure!(
        count > 0
            && c > 0
            && c.is_multiple_of(4)
            && s > 0
            && ptrs.dtype() == DType::U32
            && ptrs.numel() >= 6 * count,
        "conv_window_rollback_batched_if_lt invalid shape count={count} c={c} s={s}"
    );
    let c4 = c / 4;
    let pipeline = ctx.pipeline(
        "conv_window_rollback_batched_vec4_bf16",
        SOURCE,
        MslVersion::V3_1,
    )?;
    pass.dispatch_with(
        &pipeline,
        &[ptrs.binding()],
        &[
            Param::U32(c as u32),
            Param::U32(s as u32),
            n.param(),
            Param::U32(skip_n as u32),
            Param::U32(count as u32),
        ],
        Grid::Threads { grid: (c4, count, 1), threadgroup: (256.min(c4), 1, 1) },
    )
}

/// Causal conv1d + SiLU over `[M, C]`; separate window buffers avoid tile races.
pub fn conv1d_prefill(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    window_in: &Tensor,
    window_out: &Tensor,
    x: &Tensor,
    w: &Tensor,
    out: &Tensor,
) -> Result<()> {
    ensure!(x.shape().len() == 2, "x must be [M, C]");
    let (m, c) = (x.shape()[0], x.shape()[1]);
    let kd = w.numel() / c;
    ensure!(w.numel() == kd * c, "weight numel {} not a multiple of C {c}", w.numel());
    ensure!((2..=9).contains(&kd), "conv kernel dim {kd} outside register window");
    for (name, t) in [("window_in", window_in), ("window_out", window_out)] {
        ensure!(t.numel() == c * (kd - 1), "{name} numel {} != C*(KD-1)", t.numel());
    }
    let (in_buf, in_off) = window_in.binding();
    let (out_buf, out_off) = window_out.binding();
    ensure!(
        !(std::ptr::eq(in_buf, out_buf) && in_off == out_off),
        "window buffers must be distinct (double-buffered)"
    );
    ensure!(out.numel() == m * c, "out numel {} != M*C", out.numel());
    let tiles = m.div_ceil(CONV1D_PREFILL_TILE).max(1);
    if cfg!(target_os = "linux")
        && kd == 4
        && c.is_multiple_of(4)
        && m >= 2
        && x.binding().1.is_multiple_of(4)
        && w.binding().1.is_multiple_of(4)
        && out.binding().1.is_multiple_of(4)
    {
        let c4 = c / 4;
        let pipeline =
            ctx.pipeline("conv1d_prefill_bf16_vec4", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[
                window_in.binding(),
                window_out.binding(),
                x.binding(),
                w.binding(),
                out.binding(),
            ],
            &[&u32_bytes(c), &u32_bytes(kd), &u32_bytes(m)],
            Grid::Threads { grid: (c4, tiles, 1), threadgroup: (256.min(c4), 1, 1) },
        );
    }
    let pipeline = ctx.pipeline("conv1d_prefill_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            window_in.binding(),
            window_out.binding(),
            x.binding(),
            w.binding(),
            out.binding(),
        ],
        &[&u32_bytes(c), &u32_bytes(kd), &u32_bytes(m)],
        Grid::Threads { grid: (c, tiles, 1), threadgroup: (256.min(c), 1, 1) },
    )
}

/// One causal conv1d + SiLU decode step. `window` (`[C, KD-1]`, bf16) is
/// shifted in place; `w` is tap-major `[KD, C]`.
pub fn conv1d_step(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    window: &Tensor,
    x: &Tensor,
    w: &Tensor,
    out: &Tensor,
) -> Result<()> {
    let c = x.numel();
    let kd = w.numel() / c;
    ensure!(w.numel() == kd * c, "weight numel {} not a multiple of C {c}", w.numel());
    ensure!(kd >= 2, "conv kernel dim {kd} < 2");
    ensure!(
        window.numel() == c * (kd - 1),
        "window numel {} != C*(KD-1)",
        window.numel()
    );
    ensure!(out.numel() == c, "out numel {} != C {c}", out.numel());
    #[cfg(target_os = "linux")]
    if kd == 4
        && c.is_multiple_of(4)
        && window.binding().1.is_multiple_of(4)
        && x.binding().1.is_multiple_of(4)
        && w.binding().1.is_multiple_of(4)
        && out.binding().1.is_multiple_of(4)
    {
        let c4 = c / 4;
        let pipeline =
            ctx.pipeline("conv1d_step_bf16_vec4", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[window.binding(), x.binding(), w.binding(), out.binding()],
            &[&u32_bytes(c), &u32_bytes(kd)],
            Grid::Threads { grid: (c4, 1, 1), threadgroup: (256.min(c4), 1, 1) },
        );
    }
    let pipeline = ctx.pipeline("conv1d_step_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[window.binding(), x.binding(), w.binding(), out.binding()],
        &[&u32_bytes(c), &u32_bytes(kd)],
        Grid::Threads { grid: (c, 1, 1), threadgroup: (256.min(c), 1, 1) },
    )
}

/// Gated RMS norm over rows of size `d` with F32 weights.
#[allow(clippy::too_many_arguments)]
pub fn gated_rmsnorm(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    gate: &Tensor,
    w: &Tensor,
    out: &Tensor,
    eps: f32,
    gate_act: GdnGate,
) -> Result<()> {
    let d = w.numel();
    ensure!(w.dtype() == DType::F32, "gated_rmsnorm weight must be F32");
    ensure!(
        x.numel().is_multiple_of(d),
        "x numel {} not a multiple of D {d}",
        x.numel()
    );
    ensure!(gate.numel() == x.numel() && out.numel() == x.numel(), "size mismatch");
    let rows = x.numel() / d;
    #[cfg(target_os = "linux")]
    if d == 128
        && rows >= 8
        && ctx.max_workgroup_invocations() >= 256
        && x.binding().1.is_multiple_of(4)
        && gate.binding().1.is_multiple_of(4)
        && w.binding().1.is_multiple_of(4)
        && out.binding().1.is_multiple_of(4)
    {
        let pipeline =
            ctx.pipeline("gated_rmsnorm_bf16_sg", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[x.binding(), gate.binding(), w.binding(), out.binding()],
            &[&u32_bytes(rows), &eps.to_ne_bytes(), &u32_bytes(gate_act as usize)],
            Grid::Threadgroups {
                groups: (rows.div_ceil(8), 1, 1),
                threadgroup: (256, 1, 1),
            },
        );
    }
    #[cfg(target_os = "linux")]
    if d == 128 {
        let pipeline =
            ctx.pipeline("gated_rmsnorm_bf16_sg128", SOURCE, MslVersion::V3_1)?;
        return pass.dispatch_at(
            &pipeline,
            &[x.binding(), gate.binding(), w.binding(), out.binding()],
            &[&u32_bytes(rows), &eps.to_ne_bytes(), &u32_bytes(gate_act as usize)],
            Grid::Threadgroups {
                groups: (rows.div_ceil(4), 1, 1),
                threadgroup: (128, 1, 1),
            },
        );
    }
    let pipeline = ctx.pipeline("gated_rmsnorm_bf16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[x.binding(), gate.binding(), w.binding(), out.binding()],
        &[&u32_bytes(d), &eps.to_ne_bytes(), &u32_bytes(gate_act as usize)],
        Grid::Threadgroups { groups: (rows, 1, 1), threadgroup: (256, 1, 1) },
    )
}

/// Fused producer-side GDN gated RMSNorm (`D == 128`) and Splash-rule dynamic
/// INT8 `MatB_i8` activation quantization with SoA F32 `(sx_b, qs_b)` row sums
/// into `scratch`.
///
/// Bit-identical to `gated_rmsnorm(x, gate, w, out, eps, gate_act)` followed
/// by `quant::quant_bf16_to_i8_g32_b_qs(out, scratch)`, eliminating the
/// intermediate BF16 round-trip, standalone quantize dispatch, and cross-die
/// barrier before `out_proj` (`gemm_q{4,8}_nt_nax_i8_m128`).
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gated_rmsnorm_to_i8_g32_b_qs<'a>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    gate: &Tensor,
    w: &Tensor,
    scratch: &'a Tensor,
    m: usize,
    num_heads: usize,
    eps: f32,
    gate_act: GdnGate,
) -> Result<(BufferBinding<'a>, BufferBinding<'a>, BufferBinding<'a>)> {
    ensure!(ctx.shader_int8(), "gated_rmsnorm_to_i8_g32_b_qs requires shaderInt8");
    let dim = GDN_HEAD_DIM;
    let k = num_heads * dim;
    ensure!(
        m > 0 && num_heads > 0 && w.numel() == dim && w.dtype() == DType::F32,
        "gated_rmsnorm_to_i8_g32_b_qs expects m > 0, H > 0, F32 w[{dim}]"
    );
    ensure!(
        x.dtype() == DType::BF16
            && gate.dtype() == DType::BF16
            && x.numel() == m * k
            && gate.numel() == m * k,
        "gated_rmsnorm_to_i8_g32_b_qs expects BF16 x/gate of {} elems",
        m * k
    );
    ensure!(
        x.binding().1.is_multiple_of(4)
            && gate.binding().1.is_multiple_of(4)
            && w.binding().1.is_multiple_of(4)
            && scratch.binding().1.is_multiple_of(4),
        "gated_rmsnorm_to_i8_g32_b_qs requires 4-byte aligned x/gate/w/scratch"
    );
    let (aq_b, sx_b, qs_b) = crate::kernels::quant::i8_b_qs_bindings(scratch, m, k)?;
    let pipe =
        ctx.pipeline("gated_rmsnorm_to_i8_g32_b_qs", SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipe,
        &[x.binding(), gate.binding(), w.binding(), aq_b, sx_b, qs_b],
        &[
            &u32_bytes(m),
            &u32_bytes(num_heads),
            &eps.to_ne_bytes(),
            &u32_bytes(gate_act as usize),
        ],
        Grid::Threadgroups {
            groups: (num_heads, m.div_ceil(16), 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    Ok((aq_b, sx_b, qs_b))
}

/// Group-64 variant of [`gated_rmsnorm_to_i8_g32_b_qs`] for affine weights with
/// `GS >= 64`: bit-identical to `gated_rmsnorm(x, gate, w, out, eps, gate_act)`
/// followed by `quant::quant_bf16_to_i8_g64_b_qs(out, scratch)`, feeding
/// `gemm_q{4,8}_nt_nax_i8_g64_m128` via `quant::gemm_quant_i8_sets_prequantized`.
#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
pub fn gated_rmsnorm_to_i8_g64_b_qs<'a>(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    x: &Tensor,
    gate: &Tensor,
    w: &Tensor,
    scratch: &'a Tensor,
    m: usize,
    num_heads: usize,
    eps: f32,
    gate_act: GdnGate,
) -> Result<(BufferBinding<'a>, BufferBinding<'a>, BufferBinding<'a>)> {
    ensure!(ctx.shader_int8(), "gated_rmsnorm_to_i8_g64_b_qs requires shaderInt8");
    let dim = GDN_HEAD_DIM;
    let k = num_heads * dim;
    ensure!(
        m > 0
            && num_heads > 0
            && k.is_multiple_of(64)
            && w.numel() == dim
            && w.dtype() == DType::F32,
        "gated_rmsnorm_to_i8_g64_b_qs expects m > 0, H > 0, K % 64 == 0, F32 w[{dim}]"
    );
    ensure!(
        x.dtype() == DType::BF16
            && gate.dtype() == DType::BF16
            && x.numel() == m * k
            && gate.numel() == m * k,
        "gated_rmsnorm_to_i8_g64_b_qs expects BF16 x/gate of {} elems",
        m * k
    );
    ensure!(
        x.binding().1.is_multiple_of(4)
            && gate.binding().1.is_multiple_of(4)
            && w.binding().1.is_multiple_of(4)
            && scratch.binding().1.is_multiple_of(4),
        "gated_rmsnorm_to_i8_g64_b_qs requires 4-byte aligned x/gate/w/scratch"
    );
    let (aq_b, sx_b, qs_b) =
        crate::kernels::quant::i8_b_qs_g64_bindings(scratch, m, k)?;
    let pipe =
        ctx.pipeline("gated_rmsnorm_to_i8_g64_b_qs", SOURCE, MslVersion::V4_0)?;
    pass.dispatch_at(
        &pipe,
        &[x.binding(), gate.binding(), w.binding(), aq_b, sx_b, qs_b],
        &[
            &u32_bytes(m),
            &u32_bytes(num_heads),
            &eps.to_ne_bytes(),
            &u32_bytes(gate_act as usize),
        ],
        Grid::Threadgroups {
            groups: (num_heads, m.div_ceil(16), 1),
            threadgroup: (128, 1, 1),
        },
    )?;
    Ok((aq_b, sx_b, qs_b))
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/gdn.rs"]
mod tests;
