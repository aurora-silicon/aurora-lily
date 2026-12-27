//! Launch selection is independent of driver availability. Check the shader
//! name together with the grid that determines which outputs it writes.

use super::*;

#[test]
fn explicit_pairs_keep_their_shape_without_int8() -> Result<()> {
    for mode in [Q8GemvMode::R1, Q8GemvMode::R2, Q8GemvMode::R4, Q8GemvMode::Base] {
        assert_eq!(
            q8_launch(mode, true, false, 8, 2, 32)?,
            Some(("glm53_gemv_q8_0_r2_m8", 16, 256))
        );
        let name = if mode == Q8GemvMode::Base {
            "glm53_gemv_q8_0_r2_m8"
        } else {
            "glm53_gemv_q8_0_r2_i8_m8"
        };
        assert_eq!(q8_launch(mode, true, true, 8, 2, 32)?, Some((name, 16, 256)));
        assert_eq!(q8_launch(mode, false, false, 4, 32, 32)?, None);
    }
    Ok(())
}

#[test]
fn shared_inputs_must_cover_every_weight_row_of_a_group() -> Result<()> {
    let select = |mode, m, group| q8_launch(mode, false, true, m, group, 31);
    assert_eq!(
        select(Q8GemvMode::R1, 4, 1)?,
        Some(("glm53_gemv_q8_0_r1_i8_m4", 8, 256))
    );
    assert_eq!(select(Q8GemvMode::R1, 5, 1)?, None);
    assert_eq!(select(Q8GemvMode::R2, 5, 3)?, None);
    assert_eq!(
        select(Q8GemvMode::R2, 5, 6)?,
        Some(("glm53_gemv_q8_0_r2_i8_m5", 16, 256))
    );
    assert_eq!(select(Q8GemvMode::R4, 5, 6)?, None);
    for group in [4, 31] {
        assert_eq!(
            select(Q8GemvMode::R4, 5, group)?,
            Some(("glm53_gemv_q8_0_r4_i8_m5", 8, 64))
        );
    }
    Ok(())
}
