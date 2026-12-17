//! Mistral 5 Nano Preview, from the original consolidated NemoChonk shards.
//! The layer numbers in the checkpoint are positions in the hybrid pattern.
//! An E belongs to the preceding mixer (including its pre-mixer shortcut).

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

#[cfg(target_os = "linux")]
mod model;
#[cfg(target_os = "linux")]
mod weights;
#[cfg(target_os = "linux")]
pub use model::Nano;
pub(crate) mod tokenizer;

pub const ARCH: &str = "mistral5_nano";
#[cfg(target_os = "linux")]
const ROWS: usize = 8;
pub const VOCAB: usize = 262144;
pub const CONTEXT: usize = 1048576;
const PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

pub fn candidate(dir: &Path) -> bool {
    !dir.join("config.json").exists() && dir.join("params.json").is_file()
}

/// Refuse variants before allocating the resident banks. In particular Flash
/// uses different dimensions and a different routing rule.
pub fn config(dir: &Path) -> Result<Value> {
    check_config(dir, false)
}

fn check_config(dir: &Path, mtp: bool) -> Result<Value> {
    let p: Value = serde_json::from_slice(&std::fs::read(dir.join("params.json"))?)?;
    let expected = json!({
        "dim":3072,"n_layers":72,"head_dim":256,"n_heads":16,"n_kv_heads":1,
        "hidden_dim":12288,"vocab_size":VOCAB,"max_position_embeddings":CONTEXT,
        "hybrid_layer_pattern":PATTERN,"norm_eps":1e-5,"nope":"nope",
        "ffn_type":"squared_relu","squared_relu_tanh_clamp_scale":16.0,
        "moe":{"num_experts":512,"num_experts_per_tok":10,"routed_scale":3.16,
        "expert_hidden_dim":4096,"expert_latent_dim":768,"num_shared_experts":1,
        "shortcut_moe_pos1":true,"expert_latent_rms_norm":true,"router_bias_space":"score",
        "renorm_strategy":"NORMALIZED_SIGMOID"},
        "gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64,
        "conv_kernel_size":4,"num_householder":3,"output_gate":"mamba2","decay":{"activation":"softplus","lower_bound":null}},
        "residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}},
        "dsa":{"topk":2048,"n_heads":4,"head_dim":128,"norm_eps":1e-6,"rope_head_dim":0},
        "converted":{"PackMxfp4RoutedExperts":true}
    });
    fn check(p: &Value, want: &Value, key: &str) -> Result<()> {
        if let Some(fields) = want.as_object() {
            for (k, v) in fields {
                check(
                    p.get(k).with_context(|| {
                        format!("Mistral 5 Nano requires {key}.{k}")
                    })?,
                    v,
                    &format!("{key}.{k}"),
                )?;
            }
        } else {
            ensure!(
                p == want,
                "unsupported Mistral 5 Nano {key}: expected {want}, got {p}"
            );
        }
        Ok(())
    }
    check(&p, &expected, "params")?;
    if mtp {
        check(
            &p,
            &json!({"mtp":{
                "n_layers":1,"depth":3,"target_activation_layers":"-1","norm_strategy":"megatron",
                "is_moe":true,"nope":"nope","shortcut_moe":true,
                "dsa":{"topk":2048,"n_heads":4,"head_dim":128,"norm_eps":1e-6,"rope_head_dim":0}
            }}),
            "params",
        )?;
    }
    Ok(json!({"model_type":ARCH,"eos_token_id":2,"max_position_embeddings":CONTEXT}))
}

#[cfg(test)]
#[path = "../../tests/unit/mistral5.rs"]
mod tests;
