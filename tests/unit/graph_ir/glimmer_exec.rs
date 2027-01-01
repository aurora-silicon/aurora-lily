use super::*;

/// Only a prompt that splits its keys pays for a whole chunk of split records.
#[test]
fn split_scratch_covers_a_prompt_only_where_it_is_split() {
    let bytes = |split| partial_rows(split) * CANONICAL_PARTIAL_ROW * size_of::<f32>();
    assert_eq!(bytes(false), 34_078_720); // 32.5 MiB
    assert_eq!(bytes(true), 1_090_519_040); // 1,040 MiB
}

/// The loader accepts a projection type only if every dispatch path names a
/// kernel for it, so a load never fails at its first prompt. The matrix-unit
/// GEMMs need a bfloat extension that some shader compilers lack, so only the
/// others have to be in this build.
#[test]
fn accepted_weight_types_have_kernels() {
    let built = |name| lily_shaders::KERNELS.iter().any(|&(kernel, _)| kernel == name);
    let types = (0..=255).filter_map(GgmlType::from_id);
    let mut accepted = 0;
    for ty in types.filter(|&ty| supported_canonical_weight(ty)) {
        for m in 1..=glm53::GEMV_MAX_ROWS {
            assert!(built(glm53::gemv_name(ty, m).unwrap()), "{ty:?} m={m}");
        }
        assert!(built(glm53::sgemm_name(ty).unwrap()), "{ty:?}");
        glm53::gemm_name(ty).unwrap();
        accepted += 1;
    }
    assert_eq!(accepted, 12);

    assert!(supported_embedding(GgmlType::Iq3Xxs));
    assert!(!supported_embedding(GgmlType::Iq2Xs));
    assert!(!supported_embedding(GgmlType::Q2K));
    assert!(!supported_canonical_weight(GgmlType::Q2K));
}

/// Only prompt chunks without matrix units are cut into a job a layer; decode
/// and verify passes stay one job.
#[test]
fn prompt_layers_are_jobs_without_matrix_units() {
    assert!(!layer_jobs(1, false));
    assert!(!layer_jobs(VERIFY, false));
    assert!(layer_jobs(VERIFY + 1, false));
    assert!(layer_jobs(PREFILL_CHUNK, false));
    assert!(!layer_jobs(PREFILL_CHUNK, true));
}
