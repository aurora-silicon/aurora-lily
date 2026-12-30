use super::*;

/// Only a prompt that splits its keys pays for a whole chunk of split records.
#[test]
fn split_scratch_covers_a_prompt_only_where_it_is_split() {
    let bytes = |split| partial_rows(split) * CANONICAL_PARTIAL_ROW * size_of::<f32>();
    assert_eq!(bytes(false), 34_078_720); // 32.5 MiB
    assert_eq!(bytes(true), 1_090_519_040); // 1,040 MiB
}
