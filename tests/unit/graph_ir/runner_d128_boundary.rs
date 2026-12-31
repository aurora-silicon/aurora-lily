//! The runner selects decode by packed batch size before considering each
//! session's prompt length and KV format for D128 flash attention.

use super::*;
use crate::cpu_ref;
use crate::graph_ir::tests::{TempDir, write_synthetic_gguf_with_meta};

#[test]
fn d128_per_run_requires_multiple_rows_and_dense_cache() {
    assert!(!d128_prefill_eligible(1, 128, KvFormat::Bf16, || true));
    assert!(d128_prefill_eligible(2, 128, KvFormat::Bf16, || true));
    assert!(!d128_prefill_eligible(2, 128, KvFormat::Bf16, || false));
    for d in [127, 129, 256] {
        assert!(!d128_prefill_eligible(2, d, KvFormat::Bf16, || true));
    }
    for format in [KvFormat::Q4, KvFormat::Q8, KvFormat::Nvfp4, KvFormat::Nvfp4H] {
        assert!(!d128_prefill_eligible(2, 128, format, || true));
    }
}

/// A single attention op reads the same embedding as Q, K and V. This lets
/// us compare every output row before any projection or final normalization.
#[test]
fn d128_runner_decode_prefill_boundary_matches_cpu() -> Result<()> {
    const D: usize = 128;
    const CAP: usize = 32;
    let ctx = MetalContext::new_with_profile(true)?;
    let scale = 1.0 / (D as f32).sqrt();
    let mut spec = crate::graph_ir::example_llama_spec();
    spec.dims.vocab_size = CAP;
    spec.dims.hidden_size = D;
    spec.dims.num_layers = 1;
    spec.dims.num_attention_heads = 1;
    spec.dims.num_key_value_heads = 1;
    spec.dims.head_dim = D;
    spec.dims.max_position_embeddings = CAP;
    spec.dims.tie_word_embeddings = true;
    spec.embeddings.lm_head = None;
    spec.layer_schedule = vec!["attention".into()];
    spec.layer_templates = BTreeMap::from([(
        "attention".into(),
        vec![GraphOp::GqaAttention {
            q: "x".into(),
            k: "x".into(),
            v: "x".into(),
            output: "attn".into(),
            num_q_heads: 1,
            num_kv_heads: 1,
            head_dim: D,
            scale: Some(scale),
            sliding_window: None,
            logit_softcap: None,
            gate: None,
            kv_source_layer: None,
            rel_pos: false,
            zero_sink: false,
            l2_clip: None,
            log_tau: false,
        }],
    )]);

    let x: Vec<_> =
        (0..CAP * D).map(|i| bf16::from_f32(0.5 * (i as f32 * 0.13).sin())).collect();
    let dir = TempDir::new("d128-boundary");
    let path = write_synthetic_gguf_with_meta(
        dir.path(),
        "model.gguf",
        &[],
        &[
            (
                &spec.embeddings.embed_tokens,
                vec![D as u64, CAP as u64],
                GgmlType::Bf16 as u32,
                bytemuck::cast_slice(&x).to_vec(),
            ),
            (
                &spec.embeddings.final_norm,
                vec![D as u64],
                GgmlType::F32 as u32,
                bytemuck::cast_slice(&[1.0f32; D]).to_vec(),
            ),
        ],
    );
    let gguf = Gguf::open(&path)?;
    let mut graph = LoadedGraph::load_gguf(&ctx, &gguf, &spec)?;
    // Isolate this boundary from cache and chunk-size overrides.
    graph.kv_format = KvFormat::Bf16;
    graph.prefill_chunk = CAP;
    let exec = ExecScratch::new(&ctx, &graph, CAP)?;
    let logits = Tensor::zeros(&ctx, &[1, CAP], DType::F32)?;
    let x: Vec<_> = x.into_iter().map(bf16::to_f32).collect();
    for (m, flash) in [
        (MAX_BATCH_ROWS, false),
        (MAX_BATCH_ROWS + 1, attention::sdpa_prefill_d128_supported(&ctx)),
    ] {
        let mut state = UnifiedState::new(&ctx, &graph.state_plans(), CAP, CAP, false)?;
        let tokens: Vec<_> = (0..m as u32).collect();
        crate::metal::profile::take();
        graph.forward_chunk(&ctx, &mut state, &exec, &logits, &tokens, false)?;
        let passes = crate::metal::profile::take();
        let kernels: Vec<_> =
            passes.iter().flat_map(|p| &p.kernels).map(|k| k.name).collect();
        let flash_count = kernels
            .iter()
            .filter(|&&name| name == attention::SDPA_PREFILL_D128_KERNEL)
            .count();
        let decode_count = kernels
            .iter()
            .filter(|name| {
                name.starts_with("sdpa_decode_")
                    && !name.starts_with("sdpa_decode_combine")
            })
            .count();
        assert_eq!(flash_count, usize::from(flash), "m={m}: {kernels:?}");
        assert_eq!(decode_count, if flash { 0 } else { m }, "m={m}: {kernels:?}");

        // The only write to the named output uses its first activation buffer.
        let out = exec.acts.slots["attn"][&D][0].view(0, &[m, D])?;
        let expected = cpu_ref::causal_prefill(&x, &x, &x, (m, 1, 1, D, CAP), 0, scale);
        cpu_ref::assert_close(&out.to_f32()?, &expected, 2e-2, 2e-2);
    }
    Ok(())
}
