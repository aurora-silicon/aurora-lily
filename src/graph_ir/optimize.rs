//! Optimization pass over validated [`ModelGraphSpec`] graphs.
//!
//! Currently fuses consecutive bias-free [`GraphOp::Linear`] projections that
//! share the same `input`, `in_features`, and physical storage (dtype,
//! bit-width, and group size) across every layer where the template runs — e.g.
//! `q_proj + k_proj + v_proj` and `gate_proj + up_proj` — into a single
//! [`GraphOp::FusedLinear`].

use std::collections::BTreeMap;

use crate::gguf::Gguf;
use crate::graph_ir::spec::{
    GraphOp, ModelGraphSpec, expand_layer_template, strip_weight_suffix,
};
use crate::graph_ir::validate::WeightStorage;
use crate::safetensors::{Checkpoint, SafetensorsDType};

/// Summary of optimizations applied by [`optimize_spec_with_report`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OptimizationReport {
    /// Number of [`GraphOp::FusedLinear`] groups created across templates.
    pub fused_groups: usize,
    /// Total linear dispatches eliminated per layer (weighted by template schedule).
    pub dispatches_saved_per_layer: usize,
    /// Human-readable descriptions of each fused group.
    pub descriptions: Vec<String>,
}

/// Returns an optimized copy of `spec` with compatible consecutive `Linear`
/// ops fused into `FusedLinear`.
pub fn optimize_spec(spec: &ModelGraphSpec, ckpt: &Checkpoint) -> ModelGraphSpec {
    optimize_spec_with_report(spec, ckpt).0
}

/// Runs [`optimize_spec`] and returns an [`OptimizationReport`].
pub fn optimize_spec_with_report(
    spec: &ModelGraphSpec,
    ckpt: &Checkpoint,
) -> (ModelGraphSpec, OptimizationReport) {
    optimize_inner(spec, |wa, wb, layers, in_features| {
        all_layers_storage_compatible(ckpt, layers, wa, wb, in_features)
    })
}

/// Runs the linear-fusion pass against a GGUF checkpoint, fusing consecutive
/// bias-free [`GraphOp::Linear`] projections whose GGUF tensor types match
/// across every layer using the template.
pub fn optimize_spec_gguf(
    spec: &ModelGraphSpec,
    gguf: &Gguf,
) -> (ModelGraphSpec, OptimizationReport) {
    optimize_inner(spec, |wa, wb, layers, _in_features| {
        if layers.is_empty() {
            return false;
        }
        layers.iter().all(|&layer| {
            let a_name = format!(
                "{}.weight",
                strip_weight_suffix(&expand_layer_template(wa, layer))
            );
            let b_name = format!(
                "{}.weight",
                strip_weight_suffix(&expand_layer_template(wb, layer))
            );
            match (gguf.tensor(&a_name), gguf.tensor(&b_name)) {
                (Some(ta), Some(tb)) => ta.ty == tb.ty,
                _ => false,
            }
        })
    })
}

fn optimize_inner(
    spec: &ModelGraphSpec,
    compat: impl Fn(&str, &str, &[usize], usize) -> bool,
) -> (ModelGraphSpec, OptimizationReport) {
    let mut out = spec.clone();
    let mut report = OptimizationReport::default();

    // Map each template name to the layer indices that execute it.
    let mut tpl_layers: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (layer, tpl_name) in spec.layer_schedule.iter().enumerate() {
        tpl_layers.entry(tpl_name.clone()).or_default().push(layer);
    }

    let mut total_saved_schedule = 0usize;
    let mut new_templates = BTreeMap::new();
    for (tpl_name, ops) in &spec.layer_templates {
        let layers = tpl_layers.get(tpl_name).map(Vec::as_slice).unwrap_or(&[]);
        let mut fused_ops = Vec::with_capacity(ops.len());
        let mut i = 0usize;
        while i < ops.len() {
            if let Some((input, in_f, _, _, _)) = as_fusable_linear(&ops[i]) {
                let mut end = i + 1;
                // Cap at 4 outputs so `elementwise::split_cols_bf16` handles every
                // fused projection in a single GPU dispatch.
                while end < ops.len() && end - i < 4 {
                    let Some((next_in, next_in_f, next_out, _, _)) =
                        as_fusable_linear(&ops[end])
                    else {
                        break;
                    };
                    // Cannot fuse if input/in_features differ, if any prior op
                    // in the run overwrote the shared input activation, or if
                    // two ops in the run write to the same output activation.
                    if next_in != input || next_in_f != in_f || next_out == input {
                        break;
                    }
                    if ops[i..end]
                        .iter()
                        .filter_map(as_fusable_linear)
                        .any(|(_, _, o, _, _)| o == input || o == next_out)
                    {
                        break;
                    }
                    // Verify storage compatibility across EVERY layer executing this template.
                    let (Some((_, _, _, _, wa)), Some((_, _, _, _, wb))) =
                        (as_fusable_linear(&ops[i]), as_fusable_linear(&ops[end]))
                    else {
                        break;
                    };
                    if !compat(wa, wb, layers, in_f) {
                        break;
                    }
                    end += 1;
                }

                if end - i >= 2 {
                    let mut outputs = Vec::with_capacity(end - i);
                    let mut weights = Vec::with_capacity(end - i);
                    let mut names = Vec::with_capacity(end - i);
                    for op in &ops[i..end] {
                        let (_, _, out_name, out_f, w) =
                            as_fusable_linear(op).expect("checked fusable");
                        names.push(out_name.to_string());
                        outputs.push((out_name.to_string(), out_f));
                        weights.push(w.to_string());
                    }
                    let saved = (end - i) - 1;
                    report.fused_groups += 1;
                    report.descriptions.push(format!(
                        "{tpl_name}: fused [{}] on input {input:?}",
                        names.join(", ")
                    ));
                    if !layers.is_empty() {
                        total_saved_schedule += saved * layers.len();
                    }
                    fused_ops.push(GraphOp::FusedLinear {
                        input: input.to_string(),
                        outputs,
                        weights,
                        in_features: in_f,
                    });
                    i = end;
                    continue;
                }
            }
            fused_ops.push(ops[i].clone());
            i += 1;
        }
        new_templates.insert(tpl_name.clone(), fused_ops);
    }

    if !spec.layer_schedule.is_empty() {
        report.dispatches_saved_per_layer =
            total_saved_schedule / spec.layer_schedule.len();
    }
    out.layer_templates = new_templates;
    (out, report)
}

fn as_fusable_linear(op: &GraphOp) -> Option<(&str, usize, &str, usize, &str)> {
    match op {
        GraphOp::Linear {
            input,
            output,
            weight,
            bias: None,
            out_features,
            in_features,
        } => Some((
            input.as_str(),
            *in_features,
            output.as_str(),
            *out_features,
            weight.as_str(),
        )),
        _ => None,
    }
}

/// Returns true iff `a` and `b` resolve to identical `(dtype, bits, group_size)`
/// storage in every layer in `layers`.
fn all_layers_storage_compatible(
    ckpt: &Checkpoint,
    layers: &[usize],
    wa: &str,
    wb: &str,
    in_features: usize,
) -> bool {
    if layers.is_empty() {
        return false;
    }
    for &layer in layers {
        let sa = probe_storage(ckpt, &expand_layer_template(wa, layer), in_features);
        let sb = probe_storage(ckpt, &expand_layer_template(wb, layer), in_features);
        match (sa, sb) {
            (Some(x), Some(y)) if x == y => {}
            _ => return false,
        }
    }
    true
}

fn probe_storage(
    ckpt: &Checkpoint,
    base_or_weight: &str,
    in_features: usize,
) -> Option<WeightStorage> {
    let base = strip_weight_suffix(base_or_weight);
    let w_name = format!("{base}.weight");
    let s_name = format!("{base}.scales");
    let b_name = format!("{base}.biases");
    let wm = ckpt.meta(&w_name)?;
    if let Some(sm) = ckpt.meta(&s_name)
        && ckpt.meta(&b_name).is_none()
        && sm.dtype == SafetensorsDType::U8
    {
        return Some(WeightStorage::Mxfp8);
    }
    if let (Some(sm), Some(_bm)) = (ckpt.meta(&s_name), ckpt.meta(&b_name)) {
        if wm.dtype != SafetensorsDType::U32 {
            return None;
        }
        let w_cols = *wm.shape.last()?;
        let s_cols = *sm.shape.last()?;
        if in_features == 0
            || w_cols == 0
            || s_cols == 0
            || !in_features.is_multiple_of(s_cols)
        {
            return None;
        }
        let bits = if (32 * w_cols).is_multiple_of(in_features)
            && matches!((32 * w_cols) / in_features, 2 | 3 | 4 | 5 | 6 | 8)
        {
            (32 * w_cols) / in_features
        } else {
            return None;
        };
        let group_size = in_features / s_cols;
        Some(WeightStorage::Affine { bits, group_size })
    } else if matches!(wm.dtype, SafetensorsDType::BF16 | SafetensorsDType::F16) {
        Some(WeightStorage::Bf16)
    } else {
        None
    }
}
