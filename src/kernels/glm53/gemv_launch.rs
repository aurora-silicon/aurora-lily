//! Final GGUF GEMV selection after matrix-unit and G16 dispatches decline.
//! A kernel and its launch geometry must change together. All sets have
//! the same format and width, but alignment and height can differ.

use super::{
    GEMV_MAX_ROWS, GemvLayout, GemvMode, GemvSet, GgmlType, MetalContext, Tensor,
    gemv_name, gemv_r2_name,
};
use anyhow::{Result, ensure};

// DeepSeek V4's two-weight-rows Q8_0 kernel (`r2`: gemv_sets_r2,
// gemv_with_r2), for any activation row count so that a row computes
// the same in any run: rows of 1 024 values, a lane one task, sixteen
// rows a threadgroup (gemv_timing m = 6, 2026-11-15: 32768 x 1024
// 125 -> 110 us). Longer rows lost: the two rows' registers across the
// loop (4096 x 8192 163 -> 204 us), and with each pair's tasks split
// over two subgroups (155 us at six rows) plain decoding paid 1.5%.
// Pairs of weight rows lie inside one input group.
fn q8_launch(
    mode: Q8GemvMode,
    paired: bool,
    int8: bool,
    m: usize,
    group: usize,
    max_rows: usize,
) -> Result<Option<Launch>> {
    // The explicit paired request also works without shaderInt8. It takes
    // precedence over the ordinary R1/R4 tuning switch.
    if paired {
        let name = if int8 && mode != Q8GemvMode::Base {
            gemv_r2_i8_name(m)?
        } else {
            gemv_r2_name(m)?
        };
        return Ok(Some((name, 16, 256)));
    }
    if !int8 {
        return Ok(None);
    }
    // A shared activation must cover all rows of the work item, including
    // when an input group ends partway through a weight matrix.
    Ok(match mode {
        Q8GemvMode::R1 if m <= GEMV_MAX_ROWS => {
            Some((gemv_q8_0_r1_i8_name(m)?, 8, 256))
        }
        Q8GemvMode::R2 if group >= max_rows || group.is_multiple_of(2) => {
            Some((gemv_r2_i8_name(m)?, 16, 256))
        }
        Q8GemvMode::R4 if group >= max_rows || group.is_multiple_of(4) => {
            Some((gemv_q8_0_r4_i8_name(m)?, 8, 64))
        }
        _ => None,
    })
}

/// Pipeline, weight rows per threadgroup and threads per threadgroup.
pub(super) type Launch = (&'static str, usize, usize);

pub(super) fn select(
    ctx: &MetalContext,
    sets: &[GemvSet<'_>],
    x: &Tensor,
    m: usize,
    l: GemvLayout,
    mode: GemvMode,
    max_rows: usize,
) -> Result<Launch> {
    let w0 = sets[0].0;
    let tasks = w0.cols / 32;
    let total_rows = sets.iter().map(|(w, _)| w.rows).sum();
    let shared = l.x_group >= max_rows;
    match w0.ty {
        GgmlType::Q8_0 if tasks >= 32 => {
            let paired =
                mode == GemvMode::R2 && tasks == 32 && l.x_group.is_multiple_of(2);
            let int8 = ctx.shader_int8()
                && x.binding().1.is_multiple_of(4)
                && sets.iter().all(|(w, _)| {
                    w.t.binding().1.is_multiple_of(2) && w.row_bytes == tasks * 34
                });
            if let Some(launch) =
                q8_launch(glm53_q8_gemv_mode(m), paired, int8, m, l.x_group, max_rows)?
            {
                return Ok(launch);
            }
        }
        // M5 Max DeepSeek decode is faster with the single-row F16 kernel.
        GgmlType::F16
            if m >= 2
                && tasks >= 32
                && (shared || l.x_group.is_multiple_of(2))
                && x.binding().1.is_multiple_of(4)
                && sets.iter().all(|(w, _)| {
                    w.t.binding().1.is_multiple_of(4) && w.row_bytes == w.cols * 2
                }) =>
        {
            return Ok((gemv_f16_r2_name(m)?, 2, 32));
        }
        // Sharing X halves load traffic while retaining 16 rows per group.
        GgmlType::Bf16 if m >= 2 && tasks >= 32 && shared && total_rows >= 1024 => {
            return Ok((gemv_bf16_r2_name(m)?, 16, 256));
        }
        // Wide heads share both X loads and the zero-point correction.
        GgmlType::Q4_0
            if m == 1 && tasks >= 32 && shared && max_rows >= GEMV_R2_MIN_ROWS =>
        {
            return Ok(("glm53_gemv_q4_0_m1_r4", 32, 256));
        }
        _ => {}
    }
    let r = if shared {
        let fallback = gemv_rows_per_subgroup(w0.ty, m, total_rows);
        #[cfg(target_os = "linux")]
        if let Some(profile) = &ctx.gemv_profile
            && m == 1
            && sets.len() == 1
            && w0.ty == GgmlType::Q5K
            && w0.cols >= 1024
            && w0.cols.is_multiple_of(256)
            && max_rows.is_multiple_of(2)
            && l.x_group == max_rows
            && l.x_row_stride == w0.cols
            && (l.y_row_stride == 0 || l.y_row_stride == max_rows)
        {
            profile.choice(w0.ty, max_rows, w0.cols).unwrap_or(fallback)
        } else {
            fallback
        }
        #[cfg(not(target_os = "linux"))]
        fallback
    } else {
        1
    };
    let name = if r == 2 {
        match w0.ty {
            GgmlType::Q4K => "glm53_gemv_q4_k_m1_r2",
            GgmlType::Bf16 => "glm53_gemv_bf16_m1_r2",
            _ => "glm53_gemv_q5_k_m1_r2",
        }
    } else {
        gemv_name(w0.ty, m)?
    };
    Ok((name, 8 * (32 / tasks.min(32)) * r, 256))
}

/// Weights of more rows than this take two rows a subgroup where a kernel
/// for it exists (Q5_K at one row: Gemma's LM head).
const GEMV_R2_MIN_ROWS: usize = 32768;

/// Weight rows a subgroup of the GEMV of `ty` takes for each of its lane
/// groups at `m` rows over weights of up to `rows` rows: two for a wide
/// Q5_K at one row (they share the x loads), else one.
fn gemv_rows_per_subgroup(ty: GgmlType, m: usize, rows: usize) -> usize {
    if m == 1
        && ((ty == GgmlType::Q5K && rows >= GEMV_R2_MIN_ROWS)
            || (ty == GgmlType::Bf16 && rows >= 1024))
    {
        2
    } else {
        1
    }
}

/// The two-weight-rows BF16 GEMV of `m` (2 to 8) activation rows.
fn gemv_bf16_r2_name(m: usize) -> Result<&'static str> {
    const NAMES: [&str; 7] = [
        "glm53_gemv_bf16_r2_m2",
        "glm53_gemv_bf16_r2_m3",
        "glm53_gemv_bf16_r2_m4",
        "glm53_gemv_bf16_r2_m5",
        "glm53_gemv_bf16_r2_m6",
        "glm53_gemv_bf16_r2_m7",
        "glm53_gemv_bf16_r2_m8",
    ];
    ensure!((2..=8).contains(&m), "two-row BF16 GEMV of {m} rows");
    Ok(NAMES[m - 2])
}

/// Selects the `shaderInt8` Q8_0 GEMV kernel family (`LILY_GLM53_Q8_MODE`:
/// `base`, `r1`, `r4`, or `r2`). Unset defaults to `base` for `m <= 4`
/// (measured faster on M5 Max Gemma-4 and GLM-5.3 decode) and `r4` for `m > 4`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Q8GemvMode {
    R1,
    R4,
    R2,
    Base,
}

fn glm53_q8_gemv_mode(m: usize) -> Q8GemvMode {
    static OVERRIDE: std::sync::OnceLock<Option<Q8GemvMode>> =
        std::sync::OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        match std::env::var("LILY_GLM53_Q8_MODE").ok().as_deref() {
            None | Some("") => None,
            Some("r1") => Some(Q8GemvMode::R1),
            Some("r4") => Some(Q8GemvMode::R4),
            Some("r2") => Some(Q8GemvMode::R2),
            Some("base") => Some(Q8GemvMode::Base),
            Some(other) => {
                eprintln!(
                    "LILY_GLM53_Q8_MODE={other}: unknown value (expected r1, r4, r2, or base), using default"
                );
                None
            }
        }
    });
    ov.unwrap_or(if m <= 4 { Q8GemvMode::Base } else { Q8GemvMode::R4 })
}

/// Hardware `shaderInt8` one-weight-row-per-subgroup Q8_0 GEMV of `m` (1 to
/// 4) activation rows.
fn gemv_q8_0_r1_i8_name(m: usize) -> Result<&'static str> {
    const NAMES: [&str; GEMV_MAX_ROWS] = [
        "glm53_gemv_q8_0_r1_i8_m1",
        "glm53_gemv_q8_0_r1_i8_m2",
        "glm53_gemv_q8_0_r1_i8_m3",
        "glm53_gemv_q8_0_r1_i8_m4",
    ];
    ensure!((1..=GEMV_MAX_ROWS).contains(&m), "one-row int8 Q8_0 GEMV of {m} rows");
    Ok(NAMES[m - 1])
}

/// Hardware `shaderInt8` two-weight-rows Q8_0 GEMV of `m` (1 to 8) activation rows.
fn gemv_r2_i8_name(m: usize) -> Result<&'static str> {
    const NAMES: [&str; 8] = [
        "glm53_gemv_q8_0_r2_i8_m1",
        "glm53_gemv_q8_0_r2_i8_m2",
        "glm53_gemv_q8_0_r2_i8_m3",
        "glm53_gemv_q8_0_r2_i8_m4",
        "glm53_gemv_q8_0_r2_i8_m5",
        "glm53_gemv_q8_0_r2_i8_m6",
        "glm53_gemv_q8_0_r2_i8_m7",
        "glm53_gemv_q8_0_r2_i8_m8",
    ];
    ensure!((1..=8).contains(&m), "two-row int8 GEMV of {m} rows");
    Ok(NAMES[m - 1])
}

/// Hardware `shaderInt8` four-weight-rows Q8_0 GEMV of `m` (1 to 8) activation rows.
fn gemv_q8_0_r4_i8_name(m: usize) -> Result<&'static str> {
    const NAMES: [&str; 8] = [
        "glm53_gemv_q8_0_r4_i8_m1",
        "glm53_gemv_q8_0_r4_i8_m2",
        "glm53_gemv_q8_0_r4_i8_m3",
        "glm53_gemv_q8_0_r4_i8_m4",
        "glm53_gemv_q8_0_r4_i8_m5",
        "glm53_gemv_q8_0_r4_i8_m6",
        "glm53_gemv_q8_0_r4_i8_m7",
        "glm53_gemv_q8_0_r4_i8_m8",
    ];
    ensure!((1..=8).contains(&m), "four-row int8 Q8_0 GEMV of {m} rows");
    Ok(NAMES[m - 1])
}

/// Streaming two-weight-rows F16 GEMV of `m` (1 to 8) activation rows.
fn gemv_f16_r2_name(m: usize) -> Result<&'static str> {
    const NAMES: [&str; 8] = [
        "glm53_gemv_f16_r2_m1",
        "glm53_gemv_f16_r2_m2",
        "glm53_gemv_f16_r2_m3",
        "glm53_gemv_f16_r2_m4",
        "glm53_gemv_f16_r2_m5",
        "glm53_gemv_f16_r2_m6",
        "glm53_gemv_f16_r2_m7",
        "glm53_gemv_f16_r2_m8",
    ];
    ensure!((1..=8).contains(&m), "two-row F16 GEMV of {m} rows");
    Ok(NAMES[m - 1])
}

#[cfg(test)]
#[path = "../../../tests/unit/kernels/gemv_launch.rs"]
mod tests;
