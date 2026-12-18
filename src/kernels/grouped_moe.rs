//! Group routed pairs into (expert or cache slot, first pair, count) tiles.
//! Only the grouping pass is shared. Consumers choose their own tile height
//! and place the barrier after any independent input conversion.

use anyhow::{Result, ensure};

use super::u32_bytes;
use crate::metal::{ComputePass, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

/// The resident expert kernel strides by a literal 1024. Its slotted
/// counterpart uses the ordered scatter kernels, which stride by group size.
/// Only callers with order-independent pair results opt into parallel scatter.
#[derive(Clone, Copy)]
pub(super) enum Grouping {
    Fixed,
    Adaptive { max_wg: usize, parallel_scatter: bool },
}

impl Grouping {
    fn kernel(
        self,
        pairs: usize,
        slotted: bool,
        device_max: usize,
    ) -> (&'static str, usize) {
        let (max_wg, parallel) = match self {
            Self::Fixed if !slotted => return ("glm53_moe_group", 1024),
            Self::Fixed => (1024, false),
            Self::Adaptive { max_wg, parallel_scatter } => (max_wg, parallel_scatter),
        };
        if pairs <= 64 {
            let name =
                if slotted { "qg_moe_group_slots_small" } else { "qg_moe_group_small" };
            return (name, if pairs <= 32 { 32 } else { 64 });
        }
        let name = match (slotted, parallel) {
            (true, true) => "qg_moe_group_slots_fast",
            (true, false) => "qg_moe_group_slots",
            (false, true) => "qg_moe_group_fast",
            (false, false) => "qg_moe_group",
        };
        (name, device_max.min(max_wg))
    }
}

/// Borrow the grouping outputs independently of model-specific GEMM scratch.
pub(super) struct GroupTiles<'a> {
    pub pairs: &'a Tensor,
    pub tiles: &'a Tensor,
    pub tile_count: &'a Tensor,
}

impl GroupTiles<'_> {
    /// Returns the grid bound for the consuming GEMMs. The actual tile count
    /// stays on device, so no host readback is needed.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch(
        self,
        ctx: &MetalContext,
        pass: &ComputePass<'_>,
        sel: &Tensor,
        slot_of: Option<(&Tensor, usize)>,
        pairs: usize,
        experts: usize,
        tile_rows: usize,
        grouping: Grouping,
    ) -> Result<usize> {
        let (name, wg) =
            grouping.kernel(pairs, slot_of.is_some(), ctx.max_workgroup_invocations());
        let grid = Grid::Threadgroups { groups: (1, 1, 1), threadgroup: (wg, 1, 1) };
        let bindings = [
            sel.binding(),
            self.pairs.binding(),
            self.tiles.binding(),
            self.tile_count.binding(),
        ];
        let params = [u32_bytes(pairs), u32_bytes(experts), u32_bytes(tile_rows)];
        // The slotted ABI inserts the table before all scalar parameters.
        if let Some((table, n_slots)) = slot_of {
            ensure!(
                table.dtype() == DType::U32 && table.numel() >= experts,
                "grouped MoE slot table of {:?} len {} < {experts}",
                table.dtype(),
                table.numel()
            );
            let group = ctx.pipeline(name, "", MslVersion::V3_1)?;
            let [sel, indices, tiles, count] = bindings;
            pass.dispatch_at(
                &group,
                &[sel, indices, tiles, count, table.binding()],
                &[&params[0], &params[1], &params[2], &u32_bytes(n_slots)],
                grid,
            )?;
        } else {
            let group = ctx.pipeline(name, "", MslVersion::V3_1)?;
            pass.dispatch_at(
                &group,
                &bindings,
                &[&params[0], &params[1], &params[2]],
                grid,
            )?;
        }
        Ok(pairs.div_ceil(tile_rows) + experts)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/grouped_moe.rs"]
mod tests;
