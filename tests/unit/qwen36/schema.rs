//! Mixed projections in dense and MoE blocks use the same grouping rules
//! in the trunk and in the extra attention block used for MTP.

use super::*;
use crate::fixtures::gguf_table;

#[test]
fn mixed_projection_types_keep_routed_experts_fused() -> Result<()> {
    for mut c in [Config::agnes3_flash(), Config::qwen36_35b_a3b()] {
        c.n_layer = 2;
        c.recurrent = vec![true, false];
        let mut table: Vec<_> = expected(&c)
            .into_iter()
            .map(|s| {
                let ty = if [
                    "attn_gate.weight",
                    "ssm_beta.weight",
                    "attn_v.weight",
                    "ffn_up.weight",
                    "ffn_up_shexp.weight",
                ]
                .iter()
                .any(|name| s.name.ends_with(name))
                {
                    GgmlType::Q4K
                } else {
                    s.types[0]
                };
                (s.name, s.dims, ty)
            })
            .collect();
        let check = |table: &[_]| validate(&gguf_table("qwen-mixed", table)?, &c);
        check(&table)?;
        if c.is_moe() {
            let up =
                table.iter_mut().find(|t| t.0 == "blk.0.ffn_up_exps.weight").unwrap();
            up.2 = GgmlType::Q4K;
            assert!(check(&table).unwrap_err().to_string().contains("different types"));
        }
    }
    Ok(())
}
