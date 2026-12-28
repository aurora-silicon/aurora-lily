//! Match cooperative matrix shapes and enforce device limits before loading SPIR-V.
//! Layout probes alone may run before their corresponding layout is confirmed.

use super::{BFLOAT16_COMPONENT, Dev};
#[cfg(test)]
use super::{Context, KERNELS};
use anyhow::{Result, bail};
use ash::vk;
use std::collections::HashMap;
use std::sync::atomic::Ordering;

/// Whether a device's cooperative matrix shapes include the subgroup
/// 16 x 16 x 16 products the kernels use: f16 and bfloat inputs summed in
/// f32, and bfloat inputs summed in bfloat.
pub(super) fn matrix16(props: &[vk::CooperativeMatrixPropertiesKHR<'_>]) -> bool {
    use vk::ComponentTypeKHR as T;
    [
        (T::FLOAT16, T::FLOAT32),
        (BFLOAT16_COMPONENT, T::FLOAT32),
        (BFLOAT16_COMPONENT, BFLOAT16_COMPONENT),
    ]
    .iter()
    .all(|&(input, sum)| {
        props.iter().any(|p| {
            (p.m_size, p.n_size, p.k_size) == (16, 16, 16)
                && (p.a_type, p.b_type) == (input, input)
                && (p.c_type, p.result_type) == (sum, sum)
                && p.scope == vk::ScopeKHR::SUBGROUP
        })
    })
}

/// Whether a device's cooperative matrix shapes include the unsaturated
/// subgroup 16 x 16 x 16 SINT8 x UINT8 -> SINT32 and SINT8 x SINT8 -> SINT32
/// products.
pub(super) fn matrix16_int8(props: &[vk::CooperativeMatrixPropertiesKHR<'_>]) -> bool {
    use vk::ComponentTypeKHR as T;
    let has = |b_type| {
        props.iter().any(|p| {
            (p.m_size, p.n_size, p.k_size) == (16, 16, 16)
                && p.a_type == T::SINT8
                && p.b_type == b_type
                && (p.c_type, p.result_type) == (T::SINT32, T::SINT32)
                && p.scope == vk::ScopeKHR::SUBGROUP
                && p.saturating_accumulation == vk::FALSE
        })
    };
    has(T::UINT8) && has(T::SINT8)
}

/// Whether a device's cooperative matrix shapes include the subgroup
/// 8 x 8 x 8 bfloat product summed in f32 (supported on non-matrix-unit
/// Apple Silicon GPUs via Borealis).
pub(super) fn matrix8_bf16(props: &[vk::CooperativeMatrixPropertiesKHR<'_>]) -> bool {
    use vk::ComponentTypeKHR as T;
    props.iter().any(|p| {
        p.scope == vk::ScopeKHR::SUBGROUP
            && p.m_size == 8
            && p.n_size == 8
            && p.k_size == 8
            && p.a_type == BFLOAT16_COMPONENT
            && p.b_type == BFLOAT16_COMPONENT
            && p.c_type == T::FLOAT32
            && p.result_type == T::FLOAT32
    })
}

/// Whether a device's cooperative matrix shapes include the subgroup
/// 8 x 8 x 8 fp16 product summed in f32.
pub(super) fn matrix8_f16(props: &[vk::CooperativeMatrixPropertiesKHR<'_>]) -> bool {
    use vk::ComponentTypeKHR as T;
    props.iter().any(|p| {
        p.scope == vk::ScopeKHR::SUBGROUP
            && p.m_size == 8
            && p.n_size == 8
            && p.k_size == 8
            && p.a_type == T::FLOAT16
            && p.b_type == T::FLOAT16
            && p.c_type == T::FLOAT32
            && p.result_type == T::FLOAT32
    })
}

/// The SPIR-V capabilities a device without matrix units cannot run:
/// BFloat16TypeKHR, BFloat16DotProductKHR, BFloat16CooperativeMatrixKHR,
/// CooperativeMatrixKHR.
#[cfg(test)]
const NEEDS_MATRIX_UNITS: [u32; 4] = [5116, 5117, 5118, 6022];
pub(super) const NEEDS_BFLOAT16: [u32; 3] = [5116, 5117, 5118];
pub(super) const CAP_COOPERATIVE_MATRIX: u32 = 6022;

/// The capabilities a SPIR-V module declares: its `OpCapability`
/// instructions, which follow the 5-word header.
pub(super) fn spirv_capabilities(words: &[u32]) -> impl Iterator<Item = u32> + '_ {
    let mut at = 5;
    std::iter::from_fn(move || {
        let (&first, &cap) = (words.get(at)?, words.get(at + 1)?);
        let count = (first >> 16) as usize;
        // OpCapability (17), two words; it precedes every other instruction.
        (first & 0xffff == 17 && count == 2).then(|| {
            at += 2;
            cap
        })
    })
}

/// Whether a SPIR-V module declares any `OpTypeCooperativeMatrixKHR` with rows
/// or columns larger than 8 (e.g. 16x16 matrix-unit shaders).
pub(super) fn spirv_needs_matrix16(words: &[u32]) -> bool {
    let mut consts = HashMap::new();
    let mut at = 5usize;
    while at < words.len() {
        let first = words[at];
        let count = (first >> 16) as usize;
        let op = first & 0xffff;
        if count == 0 || at + count > words.len() {
            break;
        }
        // OpConstant (43) with a single 32-bit literal word.
        if op == 43 && count == 4 {
            consts.insert(words[at + 2], words[at + 3]);
        } else if op == 4456 && count >= 7 {
            // OpTypeCooperativeMatrixKHR: id, component, scope, rows, cols, use.
            let rows = consts.get(&words[at + 4]).copied().unwrap_or(0);
            let cols = consts.get(&words[at + 5]).copied().unwrap_or(0);
            if rows > 8 || cols > 8 {
                return true;
            }
        }
        at += count;
    }
    false
}

/// Whether a SPIR-V module declares any 16x16 (rows or cols > 8)
/// `OpTypeCooperativeMatrixKHR` with an 8-bit integer component type.
pub(super) fn spirv_needs_matrix16_int8(words: &[u32]) -> bool {
    let mut consts = HashMap::new();
    let mut int8_types = std::collections::HashSet::new();
    let mut at = 5usize;
    while at < words.len() {
        let first = words[at];
        let count = (first >> 16) as usize;
        let op = first & 0xffff;
        if count == 0 || at + count > words.len() {
            break;
        }
        // OpTypeInt (21): id, width, signedness.
        if op == 21 && count == 4 && words[at + 2] == 8 {
            int8_types.insert(words[at + 1]);
        } else if op == 43 && count == 4 {
            // OpConstant (43) with a single 32-bit literal word.
            consts.insert(words[at + 2], words[at + 3]);
        } else if op == 4456 && count >= 7 {
            // OpTypeCooperativeMatrixKHR: id, component, scope, rows, cols, use.
            let comp = words[at + 2];
            let rows = consts.get(&words[at + 4]).copied().unwrap_or(0);
            let cols = consts.get(&words[at + 5]).copied().unwrap_or(0);
            if int8_types.contains(&comp) && (rows > 8 || cols > 8) {
                return true;
            }
        }
        at += count;
    }
    false
}

/// Embedded SPIR-V bytes of a compiled Vulkan kernel, if built into this crate.
#[cfg(test)]
pub(crate) fn kernel_spirv(name: &str) -> Option<&'static [u8]> {
    KERNELS.iter().find(|(kernel, _)| *kernel == name).map(|(_, bytes)| *bytes)
}

/// Whether the SPIR-V module `bytes` declares any capability in [`NEEDS_MATRIX_UNITS`].
#[cfg(test)]
pub(crate) fn spirv_needs_matrix_units(bytes: &[u8]) -> Result<bool> {
    let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes))
        .context("decoding SPIR-V module")?;
    Ok(spirv_capabilities(&words).any(|c| NEEDS_MATRIX_UNITS.contains(&c)))
}

/// SPIR-V `OpCapability` operands declared by the compiled module `bytes`.
#[cfg(test)]
pub(crate) fn spirv_declared_capabilities(bytes: &[u8]) -> Result<Vec<u32>> {
    let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes))
        .context("decoding SPIR-V module")?;
    Ok(spirv_capabilities(&words).collect())
}

impl Dev {
    pub(super) fn check_matrix_support(&self, name: &str, words: &[u32]) -> Result<()> {
        // Without matrix units the context enables neither bfloat nor the
        // cooperative matrices: a module declaring them is invalid there,
        // and Mesa's compiler fails on it or crashes the process.
        if !self.matrix_units
            && !self.matrix8_bf16
            && let Some(cap) =
                spirv_capabilities(words).find(|c| NEEDS_BFLOAT16.contains(c))
        {
            bail!(
                "kernel '{name}' needs bfloat16 (SPIR-V capability {cap}), which this GPU lacks"
            );
        }
        let needs_cmat = spirv_capabilities(words).any(|c| c == CAP_COOPERATIVE_MATRIX);
        if needs_cmat && !self.matrix_units && !self.matrix8_bf16 && !self.matrix8_f16 {
            bail!(
                "kernel '{name}' needs cooperative matrices (SPIR-V capability {CAP_COOPERATIVE_MATRIX}), which this GPU lacks"
            );
        }
        // The probes use cooperative loads to discover the lane layout.
        // The other 16x16 shaders index registers by hand. Check this on
        // the first module load, including for direct, named dispatches.
        if needs_cmat
            && !self.matrix_layout.load(Ordering::Relaxed)
            && !(self.matrix_units && name == "cmat_bf16_layout_probe")
            && spirv_needs_matrix16(words)
        {
            bail!(
                "kernel '{name}' needs the 16x16 register layout, which this GPU lacks"
            );
        }
        if needs_cmat
            && !self.matrix16_int8.load(Ordering::Relaxed)
            && !(self.matrix16_int8_hw && name == "cmat_i8_layout_probe")
            && spirv_needs_matrix16_int8(words)
        {
            bail!(
                "kernel '{name}' needs 16x16 INT8 matrix units, which this GPU lacks"
            );
        }

        Ok(())
    }
}
