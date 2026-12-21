//! The GPU short-conv rollback (`sconv_rollback` over [`rollback_table`])
//! restores exactly the histories the CPU rollback ([`host_rollback`])
//! does, for every row a verify can keep.
use super::*;
use crate::engine::checkpoint::tests::pattern;
use crate::gguf::Value;
use crate::inkling2::config::{ARCH_LOOP, Config, tests::base_meta};
use crate::kernels::attention::KvFormat;

fn histories(st: &Inkling2State) -> Vec<u8> {
    let mut out = Vec::new();
    for s in &st.slots {
        for t in [&s.k_hist, &s.v_hist, &s.attn_hist, &s.ffn_hist] {
            out.extend_from_slice(t.contents());
        }
    }
    out
}

#[test]
fn gpu_rollback_matches_cpu_rollback_for_every_kept_row() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut m = base_meta(ARCH_LOOP, 24);
    for (name, v) in [("start", 6), ("end", 18), ("count", 3), ("gate_rank", 64)] {
        m.insert(format!("{ARCH_LOOP}.loop.{name}"), Value::U32(v));
    }
    m.insert(format!("{ARCH_LOOP}.loop.varying"), Value::Bool(false));
    let mut cfg = Config::from_metadata(&m)?;
    cfg.head_dim = 8;
    let hist_len = cfg.sconv_l_cache - 1;
    ensure!(hist_len >= 2, "a history of {hist_len} rows tests no window");
    // Rows of one verify: the anchor and seven drafts.
    let rows = 8;
    let gpu = Inkling2State::base(&ctx, &cfg, 64, 1024, ATTN_ROWS, KvFormat::Bf16)?;
    let cpu = Inkling2State::base(&ctx, &cfg, 64, 1024, ATTN_ROWS, KvFormat::Bf16)?;
    ensure!(gpu.slots.len() == cfg.n_visits && cfg.n_visits == 48);
    let mut trace = Vec::with_capacity(gpu.slots.len());
    for (i, s) in gpu.slots.iter().enumerate() {
        let (kw, h) = (s.k_hist.shape()[1], s.attn_hist.shape()[1]);
        let tr: [Tensor; 4] = [
            Tensor::zeros(&ctx, &[rows + hist_len - 1, kw], DType::F32)?,
            Tensor::zeros(&ctx, &[rows + hist_len - 1, kw], DType::F32)?,
            Tensor::zeros(&ctx, &[rows + hist_len - 1, h], DType::F32)?,
            Tensor::zeros(&ctx, &[rows + hist_len - 1, h], DType::F32)?,
        ];
        for (j, t) in tr.iter().enumerate() {
            pattern(t, 4 * i + j)?;
        }
        trace.push(tr);
    }
    let table_entries = rollback_table(&gpu.slots, &trace);
    assert_eq!(table_entries.len(), gpu.slots.len() * 4 * 3);
    let table = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&table_entries),
        &[table_entries.len() * 2],
        DType::U32,
    )?;
    let max_floats = gpu
        .slots
        .iter()
        .map(|s| s.k_hist.shape()[1].max(s.attn_hist.shape()[1]))
        .max()
        .unwrap_or(0)
        * hist_len;
    let kept_t = Tensor::zeros(&ctx, &[2], DType::U32)?;
    for kept in 1..=rows {
        // After the verify's forward pass the histories hold the last
        // `hist_len` trace rows, the state a full accept keeps.
        for st in [&gpu, &cpu] {
            host_rollback(&st.slots, &trace, rows, hist_len)?;
        }
        assert!(histories(&gpu) == histories(&cpu));
        let before = histories(&gpu);

        host_rollback(&cpu.slots, &trace, kept, hist_len)?;
        kept_t.write_bytes(bytemuck::cast_slice(&[0u32, kept as u32]))?;
        let pass = ctx.begin()?;
        ik::sconv_rollback(
            &ctx,
            &pass,
            &kept_t,
            &table,
            rows,
            hist_len,
            gpu.slots.len() * 4,
            max_floats,
        )?;
        pass.commit_wait()?;
        let after = histories(&gpu);
        assert!(after == histories(&cpu), "kept {kept} of {rows}");
        assert_eq!(after == before, kept == rows, "kept {kept} of {rows}");
    }
    Ok(())
}
