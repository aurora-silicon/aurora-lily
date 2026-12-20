use super::*;
use crate::kernels::attention::KvFormat;

const GB: u64 = 1 << 30;
/// The checkpoint's shape as `docs/low-ram-experts.md` measures it: 24 576
/// (layer, expert) slices of about 2.57 MB, 3.1 GB of resident weights.
const SLICES: u64 = 24_576;
const NUM_EXPERTS: usize = 512;
const SLICE: u64 = 2_573_000;
const EXPERTS: u64 = SLICES * SLICE;
const OTHER: u64 = 3_100_000_000;

fn plan(ram: u64, session: u64) -> Option<usize> {
    plan_expert_slots(
        footprint_target(ram, None),
        EXPERTS,
        OTHER,
        SLICES,
        NUM_EXPERTS,
        session,
        0,
    )
}

/// The plan under `--memory-limit-gb`, with `fit` the sessions' room that
/// the checkpoint must leave to count as fitting.
fn plan_limited(ram: u64, limit: u64, session: u64, fit: u64) -> Option<usize> {
    plan_expert_slots(
        footprint_target(ram, Some(limit)),
        EXPERTS,
        OTHER,
        SLICES,
        NUM_EXPERTS,
        session,
        fit,
    )
}

#[test]
fn the_storage_policy_moves_each_group_and_nothing_else() {
    use Q8Group::*;
    let l = "model.language_model.layers.3.";
    let at = |s: &str| format!("{l}{s}");
    // One base list per loader call, with the group it belongs to.
    let calls: Vec<(Vec<String>, Q8Group)> = vec![
        (
            vec![
                at("self_attn.q_proj"),
                at("self_attn.k_proj"),
                at("self_attn.v_proj"),
            ],
            Attn,
        ),
        (vec![at("self_attn.o_proj")], Attn),
        (vec!["mtp.layers.0.self_attn.o_proj".into()], Attn),
        (
            ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"]
                .iter()
                .map(|p| at(&format!("linear_attn.{p}")))
                .collect(),
            Gdn,
        ),
        (vec![at("linear_attn.out_proj")], Gdn),
        (
            vec![at("mlp.shared_expert.gate_proj"), at("mlp.shared_expert.up_proj")],
            Shared,
        ),
        (vec![at("mlp.shared_expert.down_proj")], Shared),
        (
            vec![
                "mtp.layers.0.mlp.shared_expert.gate_proj".into(),
                "mtp.layers.0.mlp.shared_expert.up_proj".into(),
            ],
            Shared,
        ),
        (vec!["lm_head".into()], Head),
        (vec!["model.language_model.embed_tokens".into()], Embed),
    ];
    let fixed_q8 = [
        at("mlp.gate"),
        at("mlp.shared_expert_gate"),
        at("self_attn.indexer.index_qk_proj"),
        "mtp.fc_hidden".to_string(),
    ];
    let experts = at("mlp.experts.gate_proj");
    // Every subset of the five groups.
    for mask in 0..32u32 {
        let groups: Vec<Q8Group> = Q8Group::ALL
            .into_iter()
            .enumerate()
            .filter(|(i, _)| mask >> i & 1 == 1)
            .map(|(_, g)| g)
            .collect();
        let policy = StoragePolicy::q8(&groups);
        for (bases, group) in &calls {
            let bases: Vec<&str> = bases.iter().map(String::as_str).collect();
            let want = if groups.contains(group) { 8 } else { 4 };
            assert_eq!(
                expected_bits(policy, &bases),
                want,
                "{bases:?} under {groups:?}"
            );
        }
        for b in &fixed_q8 {
            assert_eq!(expected_bits(policy, &[b]), 8, "{b}");
        }
        assert_eq!(expected_bits(policy, &[&experts]), 4, "experts");
    }
    // A stack that straddled two groups is no group's.
    let mixed = [at("self_attn.o_proj"), at("linear_attn.out_proj")];
    let mixed: Vec<&str> = mixed.iter().map(String::as_str).collect();
    assert_eq!(expected_bits(StoragePolicy::q8(&Q8Group::ALL), &mixed), 4);
}

#[test]
fn draft_q4_keeps_the_draft_path_4_bit_and_the_trunk_as_recorded() {
    use Q8Group::*;
    let l = "model.language_model.layers.3.";
    let trunk_attn = [
        format!("{l}self_attn.q_proj"),
        format!("{l}self_attn.k_proj"),
        format!("{l}self_attn.v_proj"),
    ];
    let trunk_attn: Vec<&str> = trunk_attn.iter().map(String::as_str).collect();
    let trunk_shared = format!("{l}mlp.shared_expert.down_proj");
    let draft_attn = [
        "mtp.layers.0.self_attn.q_proj",
        "mtp.layers.0.self_attn.k_proj",
        "mtp.layers.0.self_attn.v_proj",
    ];
    let draft_o = "mtp.layers.0.self_attn.o_proj";
    let draft_shared = [
        "mtp.layers.0.mlp.shared_expert.gate_proj",
        "mtp.layers.0.mlp.shared_expert.up_proj",
    ];
    let embed = "model.language_model.embed_tokens";
    // The q4-xl set: every draft-path group 8-bit in the trunk.
    let q4_xl_trunk = StoragePolicy::q8(&[Attn, Shared, Head, Embed]);
    let d4 = q4_xl_trunk.with_draft_q4();
    assert!(d4.draft_q4() && !q4_xl_trunk.draft_q4());
    assert_eq!(
        d4.q8_groups(),
        q4_xl_trunk.q8_groups(),
        "the trunk's groups are unchanged"
    );
    for (policy, draft) in [(q4_xl_trunk, 8), (d4, 4)] {
        assert_eq!(expected_bits(policy, &trunk_attn), 8);
        assert_eq!(expected_bits(policy, &[&trunk_shared]), 8);
        assert_eq!(expected_bits(policy, &["lm_head"]), 8);
        assert_eq!(expected_bits(policy, &[embed]), 8, "the embedding stays shared");
        assert_eq!(expected_bits(policy, &draft_attn), draft);
        assert_eq!(expected_bits(policy, &[draft_o]), draft);
        assert_eq!(expected_bits(policy, &draft_shared), draft);
        // The fixed 8-bit tensors of the head are not part of the choice.
        assert_eq!(expected_bits(policy, &["mtp.fc_embedding"]), 8);
        assert_eq!(
            expected_bits(policy, &["mtp.layers.0.self_attn.indexer.index_qk_proj"]),
            8
        );
    }
    // The head's own LM head exists exactly when the trunk's is 8-bit.
    assert_eq!(expected_bits(d4, &["mtp.lm_head"]), 4);
    assert!(d4.draft_head_copy());
    assert!(!q4_xl_trunk.draft_head_copy());
    let attn_only = StoragePolicy::q8(&[Attn]).with_draft_q4();
    assert!(!attn_only.draft_head_copy(), "a 4-bit trunk head is already 4-bit");
    assert_eq!(expected_bits(attn_only, &[draft_o]), 4);
    assert_eq!(expected_bits(attn_only, &[&format!("{l}self_attn.o_proj")]), 8);
    for g in Q8Group::ALL {
        let want = if g == Embed { d4.bits(g) } else { 4 };
        assert_eq!(d4.draft_bits(g), want, "{g:?}");
        assert_eq!(q4_xl_trunk.draft_bits(g), q4_xl_trunk.bits(g), "{g:?}");
    }
}

#[test]
fn the_legacy_policies_are_the_group_sets_they_stand_for() {
    use Q8Group::*;
    assert_eq!(StoragePolicy::Q4, StoragePolicy::q8(&[]));
    assert_eq!(StoragePolicy::Q4.q8_groups(), []);
    assert_eq!(
        StoragePolicy::q8(&Q8Group::DENSE).q8_groups(),
        [Attn, Gdn, Shared, Head]
    );
}

#[test]
fn a_machine_that_holds_the_checkpoint_plans_nothing_whatever_the_session() {
    assert_eq!(plan(128 * GB, 0), None);
    // The session reserve does not decide whether the checkpoint fits: a
    // machine that holds it keeps its usual session budget.
    assert_eq!(plan(128 * GB, 9 * GB), None);
}

#[test]
fn the_session_reserve_comes_out_of_the_experts_slot_for_slot() {
    let without = plan(64 * GB, 0).expect("64 GB needs the cache");
    for session in [4_900_000_000u64, 9_000_000_000] {
        let with = plan(64 * GB, session).expect("still the cache");
        let cost = without - with;
        let expected = (session / SLICE) as usize;
        assert!(
            cost.abs_diff(expected) <= 1,
            "{session}: {cost} slots, expected {expected}"
        );
    }
}

#[test]
fn a_longer_context_keeps_fewer_experts_resident() {
    let at_131k = plan(64 * GB, 4_900_000_000).unwrap();
    let at_262k = plan(64 * GB, 9_000_000_000).unwrap();
    assert!(at_262k < at_131k, "{at_262k} vs {at_131k}");
}

#[test]
fn the_footprint_target_is_memory_less_the_reserve_lowered_by_a_limit() {
    // 12 GB up to 72 GB of memory, a sixth above.
    assert_eq!(footprint_target(64 * GB, None), 52 * GB);
    assert_eq!(footprint_target(128 * GB, None), 128 * GB - 128 * GB / 6);
    assert_eq!(footprint_target(64 * GB, Some(44 * GB)), 44 * GB);
    // A limit never hands out the reserve.
    assert_eq!(footprint_target(64 * GB, Some(56 * GB)), 52 * GB);
    assert_eq!(footprint_target(8 * GB, None), 0);
}

#[test]
fn a_limit_at_or_above_the_reserve_changes_nothing() {
    // The field report's `--memory-gb 56` on 64 GB, read as a limit.
    for limit in [52 * GB, 56 * GB, 64 * GB, 1024 * GB] {
        assert_eq!(
            plan_limited(64 * GB, limit, 2_700_000_000, 5 * GB),
            plan(64 * GB, 2_700_000_000)
        );
    }
}

#[test]
fn a_limit_below_the_reserve_comes_out_of_the_slab_gb_for_gb() {
    let session = 2_700_000_000;
    let full = plan(64 * GB, session).unwrap();
    let limited = plan_limited(64 * GB, 44 * GB, session, 5 * GB).unwrap();
    let expected = (8 * GB / SLICE) as usize;
    assert!(
        (full - limited).abs_diff(expected) <= 1,
        "{} slots fewer, expected {expected}",
        full - limited
    );
}

#[test]
fn a_limit_engages_the_cache_on_a_machine_that_holds_the_checkpoint() {
    assert_eq!(plan(128 * GB, 0), None);
    assert!(plan_limited(128 * GB, 60 * GB, 0, 5 * GB).is_some());
}

#[test]
fn under_a_limit_the_checkpoint_fits_only_with_room_for_the_sessions() {
    // Weights and scratch take 71.7 GB: 72 GB holds them, not a session.
    let limit = 72_000_000_000;
    assert_eq!(plan_limited(128 * GB, limit, 0, 0), None);
    assert!(plan_limited(128 * GB, limit, 0, 5 * GB).is_some());
    assert_eq!(plan_limited(128 * GB, limit + 6 * GB, 0, 5 * GB), None);
}

#[test]
fn the_slab_never_drops_below_two_layers() {
    assert_eq!(plan(16 * GB, 9 * GB), Some(2 * NUM_EXPERTS));
}

/// The formula the plan reserves from, on the real checkpoint's config
/// (config.json only, no weights, so no instance lock): a token costs the
/// server's reported 30 784 B with the draft head, and one full session is
/// the per-token caches plus the recurrent state and its checkpoints.
#[test]
#[ignore = "requires LILY_MODEL_DIR_FLASH (reads config.json only)"]
fn a_session_costs_its_tokens_plus_the_recurrent_state() {
    let Ok(dir) = std::env::var("LILY_MODEL_DIR_FLASH") else { return };
    let cfg = Qwen4ExpConfig::from_model_dir(&dir).expect("config");
    let at_format = |format, mtp, tokens, checkpoints| {
        super::super::model::session_bytes(&cfg, mtp, format, tokens, checkpoints)
            .unwrap()
    };
    let at =
        |mtp, tokens, checkpoints| at_format(KvFormat::Bf16, mtp, tokens, checkpoints);
    // Whole capacity steps, so the rounding does not blur the difference.
    let (short, long) = (65_536usize, 131_072usize);
    let per_token = (at(true, long, 0) - at(true, short, 0)) / (long - short) as u64;
    assert_eq!(per_token, 30_784, "the server's B/token of context");
    // q8 K/V: 13 attention layers x (2 caches x 2 heads x (256 B + 8 scales
    // x 2 B) + 256 B of indexer keys + 64 B of block keys).
    let q8 = |tokens| at_format(KvFormat::Q8, true, tokens, 0);
    assert_eq!((q8(long) - q8(short)) / (long - short) as u64, 18_304, "q8 B/token");
    // nvfp4 K/V: 13 attention layers x (2 caches x 2 heads x (128 B + 16 B) + 256 B + 64 B).
    let nvfp4 = |tokens| at_format(KvFormat::Nvfp4, true, tokens, 0);
    assert_eq!(
        (nvfp4(long) - nvfp4(short)) / (long - short) as u64,
        11_648,
        "nvfp4 B/token"
    );
    let exact_snap = super::super::model::session_bytes_for(
        &cfg,
        true,
        KvFormat::Nvfp4,
        crate::kernels::state_codec::CachedStates::Exact,
        short,
        1,
    )
    .unwrap()
        - super::super::model::session_bytes_for(
            &cfg,
            true,
            KvFormat::Nvfp4,
            crate::kernels::state_codec::CachedStates::Exact,
            short,
            0,
        )
        .unwrap();
    let int8_snap = super::super::model::session_bytes_for(
        &cfg,
        true,
        KvFormat::Nvfp4,
        crate::kernels::state_codec::CachedStates::Int8,
        short,
        1,
    )
    .unwrap()
        - super::super::model::session_bytes_for(
            &cfg,
            true,
            KvFormat::Nvfp4,
            crate::kernels::state_codec::CachedStates::Int8,
            short,
            0,
        )
        .unwrap();
    assert!(
        int8_snap * 3 < exact_snap,
        "int8_snap={int8_snap} exact_snap={exact_snap}"
    );
    // Without the draft head, one attention layer fewer.
    assert!(at(false, long, 0) < at(true, long, 0));
    // Checkpoints add a snapshot each.
    let snapshot = at(false, long, 1) - at(false, long, 0);
    assert_eq!(at(false, long, 3) - at(false, long, 0), 3 * snapshot);
    let one = at(false, long, 3);
    let full = at(false, 262_144, 3);
    println!(
        "one session under the expert cache: {one} B at 131 072 tokens, {full} B at 262 144"
    );
    assert!((4_000_000_000..5_000_000_000).contains(&one), "131 072 tokens: {one} B");
    assert!((7_500_000_000..9_000_000_000).contains(&full), "262 144 tokens: {full} B");
}

/// The widths the loaded model reads match the config's policy: the trunk's
/// at `StoragePolicy::bits`, the draft head's projections and the LM head
/// its logits use at `draft_bits` (its own `mtp.lm_head` exactly when
/// `draft_head_copy`). Any conversion with the draft head; a `--draft-q4`
/// one exercises the copy.
#[test]
#[ignore = "requires LILY_MODEL_DIR_FLASH (a conversion with the draft head)"]
fn the_draft_head_reads_the_widths_the_config_records() {
    use crate::engine::{LanguageModel, LoadOptions};
    use crate::metal::MetalContext;
    use crate::qwen4exp::Qwen4ExpModel;
    use Q8Group::*;
    let Ok(dir) = std::env::var("LILY_MODEL_DIR_FLASH") else { return };
    let ctx = MetalContext::new().expect("metal context");
    let model = <Qwen4ExpModel as LanguageModel>::load(
        &ctx,
        Path::new(&dir),
        &LoadOptions { mtp_drafts: 2, ..LoadOptions::default() },
    )
    .expect("load");
    let storage = model.config.storage;
    let w = &model.weights;
    let mtp = w.mtp.as_ref().expect("the checkpoint has a draft head");
    assert_eq!(w.lm_head.affine().unwrap().bits, storage.bits(Head), "trunk lm_head");
    assert_eq!(
        w.embed_tokens.affine().unwrap().bits,
        storage.bits(Embed),
        "embed_tokens"
    );
    let Mixer::Attn(attn) = &mtp.layer.mixer else { panic!("the head is attention") };
    assert_eq!(
        attn.qkv_proj.affine().unwrap().bits,
        storage.draft_bits(Attn),
        "head q|k|v"
    );
    assert_eq!(
        attn.o_proj.affine().unwrap().bits,
        storage.draft_bits(Attn),
        "head o_proj"
    );
    let shared = &mtp.layer.ffn.shared;
    assert_eq!(
        shared.gate_up_proj.affine().unwrap().bits,
        storage.draft_bits(Shared),
        "head shared gate|up"
    );
    assert_eq!(
        shared.down_proj.affine().unwrap().bits,
        storage.draft_bits(Shared),
        "head shared down"
    );
    assert_eq!(mtp.lm_head.is_some(), storage.draft_head_copy());
    let head = mtp.head(&w.lm_head);
    assert_eq!(
        head.affine().unwrap().bits,
        storage.draft_bits(Head),
        "the head's LM head"
    );
    head.expect_features(model.config.vocab_size, model.config.hidden_size, "head")
        .expect("the head's LM head shape");
    eprintln!(
        "{dir}: trunk head {}-bit, draft head attn {} / shared {} / logits {}-bit ({})",
        w.lm_head.affine().unwrap().bits,
        attn.qkv_proj.affine().unwrap().bits,
        shared.down_proj.affine().unwrap().bits,
        head.affine().unwrap().bits,
        if mtp.lm_head.is_some() {
            "its own mtp.lm_head"
        } else {
            "the trunk's lm_head"
        }
    );
}

#[test]
fn native_plan_streams_experts_when_ram_is_larger_than_the_gpu_heap() {
    let ram = Some(128 * GB);
    let limit = native_footprint_limit(ram, None, 61 * GB);
    assert_eq!(limit, Some(61 * GB - crate::engine::memory::GPU_WORKING_SET_HEADROOM));
    let slots =
        plan_expert_slots(limit.unwrap(), EXPERTS, OTHER, SLICES, NUM_EXPERTS, 0, 0)
            .expect("experts exceed the GPU heap");
    assert!(slots >= NUM_EXPERTS * 2 && slots < SLICES as usize);
    assert_eq!(native_footprint_limit(ram, Some(40 * GB), 61 * GB), Some(40 * GB));
    assert_eq!(native_footprint_limit(ram, None, 0), None);
    assert_eq!(native_footprint_limit(ram, None, 128 * GB), None);
}

#[test]
fn unpack_q6_to_q8_is_bit_exact_and_matches_dequant() {
    use crate::weights::unpack_q6_to_q8_bytes;
    let (rows, k) = (5usize, 2048usize);
    let mut vals = vec![0u8; rows * k];
    for r in 0..rows {
        for c in 0..k {
            // Cover 0, 63, and all values crossing 32-bit word boundaries.
            vals[r * k + c] = match (r, c % 16) {
                (0, 0) => 0,
                (0, 5) => 63,
                (0, 10) => 63,
                (0, 15) => 63,
                _ => ((r * 19 + c * 7 + (c / 16) * 3) & 0x3F) as u8,
            };
        }
    }
    let src_words = k * 6 / 32;
    let mut packed = vec![0u32; rows * src_words];
    for r in 0..rows {
        for chunk in 0..(k / 16) {
            let mut bits = [0u32; 3];
            for i in 0..16 {
                let q = vals[r * k + chunk * 16 + i] as u32;
                let bp = i * 6;
                let wi = bp / 32;
                let bo = bp % 32;
                bits[wi] |= q << bo;
                if bo > 26 {
                    bits[wi + 1] |= q >> (32 - bo);
                }
            }
            let base = r * src_words + chunk * 3;
            packed[base..base + 3].copy_from_slice(&bits);
        }
    }
    let mut dst = vec![0u8; rows * k];
    unpack_q6_to_q8_bytes(bytemuck::cast_slice(&packed), &mut dst, rows, k)
        .expect("unpack q6 -> q8");
    assert_eq!(dst, vals, "unpacked 8-bit codes must match original 6-bit values");
}

#[test]
fn upscale_bf16_groups_repeats_each_group_exactly() {
    use crate::weights::upscale_bf16_groups;
    use half::bf16;
    let rows = 3usize;
    let src_cols = 4usize;
    let src_u16: Vec<u16> = (0..rows * src_cols)
        .map(|i| bf16::from_f32(0.125 + i as f32 * 0.25).to_bits())
        .collect();
    for repeat in [2usize, 4usize] {
        let mut dst = vec![0u8; rows * src_cols * repeat * 2];
        upscale_bf16_groups(
            bytemuck::cast_slice(&src_u16),
            &mut dst,
            rows,
            src_cols,
            repeat,
        );
        let got: &[u16] = bytemuck::cast_slice(&dst);
        for r in 0..rows {
            for g in 0..src_cols {
                for rep in 0..repeat {
                    assert_eq!(
                        got[r * src_cols * repeat + g * repeat + rep],
                        src_u16[r * src_cols + g]
                    );
                }
            }
        }
    }
}

fn write_safetensors(
    path: &Path,
    tensors: &[(String, &'static str, Vec<usize>, Vec<u8>)],
) {
    use std::io::Write as _;
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, dtype, shape, bytes) in tensors {
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + bytes.len()],
            }),
        );
        offset += bytes.len();
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut f = std::fs::File::create(path).expect("create safetensors");
    f.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&header_bytes).unwrap();
    for (_, _, _, bytes) in tensors {
        f.write_all(bytes).unwrap();
    }
}

fn pack_affine(vals: &[u8], rows: usize, k: usize, bits: usize) -> Vec<u8> {
    match bits {
        8 => vals.to_vec(),
        4 => {
            let mut out = vec![0u8; rows * (k / 2)];
            for i in (0..vals.len()).step_by(2) {
                out[i / 2] = (vals[i] & 0xF) | ((vals[i + 1] & 0xF) << 4);
            }
            out
        }
        6 => {
            let words = k * 6 / 32;
            let mut packed = vec![0u32; rows * words];
            for r in 0..rows {
                for chunk in 0..(k / 16) {
                    let mut w = [0u32; 3];
                    for i in 0..16 {
                        let q = (vals[r * k + chunk * 16 + i] & 0x3F) as u32;
                        let bp = i * 6;
                        let wi = bp / 32;
                        let bo = bp % 32;
                        w[wi] |= q << bo;
                        if bo > 26 {
                            w[wi + 1] |= q >> (32 - bo);
                        }
                    }
                    let b = r * words + chunk * 3;
                    packed[b..b + 3].copy_from_slice(&w);
                }
            }
            bytemuck::cast_slice(&packed).to_vec()
        }
        other => panic!("unsupported test bits {other}"),
    }
}

fn push_quant(
    tensors: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    base: &str,
    lead: &[usize],
    k: usize,
    gs: usize,
    bits: usize,
    seed: u32,
) -> (Vec<u8>, Vec<u16>, Vec<u16>) {
    use half::bf16;
    let rows: usize = lead.iter().product();
    let mask = ((1u32 << bits) - 1) as u8;
    let vals: Vec<u8> = (0..rows * k)
        .map(|i| (((i as u32).wrapping_mul(17).wrapping_add(seed)) & mask as u32) as u8)
        .collect();
    let codes = pack_affine(&vals, rows, k, bits);
    let cols = k * bits / 32;
    let groups = k / gs;
    let scales: Vec<u16> = (0..rows * groups)
        .map(|i| {
            bf16::from_f32(0.01 + ((i as u32 + seed) % 31) as f32 * 0.002).to_bits()
        })
        .collect();
    let biases: Vec<u16> = (0..rows * groups)
        .map(|i| {
            bf16::from_f32(-0.1 + ((i as u32 + seed) % 23) as f32 * 0.01).to_bits()
        })
        .collect();
    let mut w_shape = lead.to_vec();
    w_shape.push(cols);
    let mut g_shape = lead.to_vec();
    g_shape.push(groups);
    tensors.push((format!("{base}.weight"), "U32", w_shape, codes));
    tensors.push((
        format!("{base}.scales"),
        "BF16",
        g_shape.clone(),
        bytemuck::cast_slice(&scales).to_vec(),
    ));
    tensors.push((
        format!("{base}.biases"),
        "BF16",
        g_shape,
        bytemuck::cast_slice(&biases).to_vec(),
    ));
    (vals, scales, biases)
}

fn push_bf16(
    tensors: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    name: &str,
    shape: &[usize],
    val: f32,
) {
    use half::bf16;
    let n: usize = shape.iter().product();
    let data: Vec<u16> = vec![bf16::from_f32(val).to_bits(); n];
    tensors.push((
        name.to_string(),
        "BF16",
        shape.to_vec(),
        bytemuck::cast_slice(&data).to_vec(),
    ));
}

#[test]
fn omlx_synthetic_oq8e_and_oq4e_load_end_to_end() {
    use crate::config::QuantizationConfig;
    use crate::gguf::GgmlType;
    use crate::qwen4exp::config::{
        GateAct, IndexerConfig, MtpConfig, PleConfig, RopeParameters,
    };
    use half::bf16;

    let ctx = MetalContext::new().expect("metal context");

    for (tag, expert_bits, head_bits, ple_bits, weight_scale, expect_err) in [
        ("oq8e", 8usize, 8usize, 8usize, 1.0f32, false),
        ("oq4e", 4usize, 6usize, 4usize, 1.0f32, false),
        ("bad_scale", 8usize, 8usize, 8usize, 1.25f32, true),
    ] {
        let dir = std::env::temp_dir()
            .join(format!("lily-omlx-load-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");

        let h = 128usize;
        let hc_count = 4usize;
        let wide = h * hc_count;
        let hc_lowrank = 32usize;
        let vocab = 16usize;
        let e = 2usize;
        let moe_i = 64usize;
        let shared_i = 64usize;
        let nq = 4usize;
        let nkv = 2usize;
        let hd = 16usize;
        let idx_n = 4usize;
        let idx_d = 16usize;
        let lk = 2usize;
        let lv = 4usize;
        let lkd = 16usize;
        let lvd = 16usize;
        let conv_k = 4usize;
        let conv_c = 2 * lk * lkd + lv * lvd;
        let dim_v = lv * lvd;
        let ple_heads = 16usize;
        let ple_head_dim = h / ple_heads;
        let ple_gs = 8usize;
        let ple_shards = 2usize;
        let rows_per_shard = 16usize;

        let mut cfg = Qwen4ExpConfig {
            hidden_size: h,
            num_hidden_layers: 2,
            layer_types: vec![LayerType::LinearAttention, LayerType::FullAttention],
            vocab_size: vocab,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 4096,
            eos_token_id: crate::config::EosTokenIds::Many(vec![248046, 248044]),
            num_experts: e,
            num_experts_per_tok: 2,
            moe_intermediate_size: moe_i,
            shared_expert_intermediate_size: shared_i,
            norm_topk_prob: true,
            num_attention_heads: nq,
            num_key_value_heads: nkv,
            head_dim: hd,
            rope_parameters: RopeParameters {
                rope_theta: 10_000_000.0,
                partial_rotary_factor: 0.25,
                mrope_section: Some(vec![11, 11, 10]),
                mrope_interleaved: Some(true),
            },
            linear_num_key_heads: lk,
            linear_num_value_heads: lv,
            linear_key_head_dim: lkd,
            linear_value_head_dim: lvd,
            linear_conv_kernel_dim: conv_k,
            gdn_gate: GateAct::Sigmoid,
            hc_count,
            hc_lowrank,
            ple: Some(PleConfig {
                layer: 1,
                embed_dim: h,
                conv_kernel_size: 4,
                ngram_size: 3,
                heads_per_ngram: 8,
                eos_token_id: 248046,
                layer_multipliers: Vec::new(),
                head_vocab_sizes: Vec::new(),
                head_offsets: Vec::new(),
                padded_vocab_size: 0,
                table_shards: ple_shards,
                quantization: QuantizationConfig { group_size: 64, bits: expert_bits },
            }),
            indexer: IndexerConfig {
                n_heads: idx_n,
                head_dim: idx_d,
                budget: 2048,
                compress_ratio: 4,
            },
            quantization: QuantizationConfig { group_size: 64, bits: expert_bits },
            storage: StoragePolicy::Q4,
            mtp: Some(MtpConfig { layers: 1, rope_theta: 10_000_000.0 }),
            vision: None,
            gguf_down_cols: None,
            checkpoint_layout: CheckpointLayout::Omlx,
        };

        let mut tensors = Vec::new();
        let p_model = OMLX_PREFIX;
        push_quant(
            &mut tensors,
            &format!("{p_model}embed_tokens"),
            &[vocab],
            h,
            64,
            expert_bits,
            1,
        );
        let (head_vals, head_scales, head_biases) =
            push_quant(&mut tensors, OMLX_LM_HEAD, &[vocab], h, 64, head_bits, 2);

        let push_hc = |t: &mut Vec<_>, p: &str, with_inject: bool, seed: u32| {
            push_bf16(t, &format!("{p}hc_norm.weight"), &[wide], 0.1);
            push_quant(
                t,
                &format!("{p}input_mix_weight_down"),
                &[hc_lowrank],
                wide,
                64,
                expert_bits,
                seed,
            );
            push_quant(
                t,
                &format!("{p}input_mix_weight_up"),
                &[wide],
                hc_lowrank,
                32,
                expert_bits,
                seed + 1,
            );
            if with_inject {
                push_quant(
                    t,
                    &format!("{p}block_inject_weight"),
                    &[hc_count],
                    wide,
                    64,
                    expert_bits,
                    seed + 2,
                );
            }
        };
        let push_ffn = |t: &mut Vec<_>, p: &str, seed: u32| {
            push_bf16(t, &format!("{p}mlp.gate.weight"), &[e, h], 0.25);
            push_quant(
                t,
                &format!("{p}mlp.switch_mlp.gate_proj"),
                &[e, moe_i],
                h,
                64,
                expert_bits,
                seed,
            );
            push_quant(
                t,
                &format!("{p}mlp.switch_mlp.up_proj"),
                &[e, moe_i],
                h,
                64,
                expert_bits,
                seed + 1,
            );
            push_quant(
                t,
                &format!("{p}mlp.switch_mlp.down_proj"),
                &[e, h],
                moe_i,
                64,
                expert_bits,
                seed + 2,
            );
            push_quant(
                t,
                &format!("{p}mlp.shared_expert.gate_proj"),
                &[shared_i],
                h,
                128,
                expert_bits,
                seed + 3,
            );
            push_quant(
                t,
                &format!("{p}mlp.shared_expert.up_proj"),
                &[shared_i],
                h,
                128,
                expert_bits,
                seed + 4,
            );
            push_quant(
                t,
                &format!("{p}mlp.shared_expert.down_proj"),
                &[h],
                shared_i,
                64,
                expert_bits,
                seed + 5,
            );
            push_quant(
                t,
                &format!("{p}mlp.shared_expert_gate"),
                &[1],
                h,
                64,
                expert_bits,
                seed + 6,
            );
        };
        let push_attn = |t: &mut Vec<_>, p: &str, seed: u32| {
            push_quant(
                t,
                &format!("{p}self_attn.q_proj"),
                &[2 * nq * hd],
                h,
                64,
                expert_bits,
                seed,
            );
            push_quant(
                t,
                &format!("{p}self_attn.k_proj"),
                &[nkv * hd],
                h,
                128,
                expert_bits,
                seed + 1,
            );
            push_quant(
                t,
                &format!("{p}self_attn.v_proj"),
                &[nkv * hd],
                h,
                128,
                expert_bits,
                seed + 2,
            );
            push_bf16(t, &format!("{p}self_attn.q_norm.weight"), &[hd], 0.0);
            push_bf16(t, &format!("{p}self_attn.k_norm.weight"), &[hd], 0.0);
            push_quant(
                t,
                &format!("{p}self_attn.o_proj"),
                &[h],
                nq * hd,
                64,
                expert_bits,
                seed + 3,
            );
            push_quant(
                t,
                &format!("{p}self_attn.indexer.index_qk_proj"),
                &[(idx_n + 1) * idx_d],
                h,
                64,
                expert_bits,
                seed + 4,
            );
            push_bf16(
                t,
                &format!("{p}self_attn.indexer.q_layernorm.weight"),
                &[idx_d],
                0.0,
            );
            push_bf16(
                t,
                &format!("{p}self_attn.indexer.k_layernorm.weight"),
                &[idx_d],
                0.0,
            );
        };

        push_hc(&mut tensors, &format!("{p_model}hyper_connection_mixer."), false, 10);

        // Layer 0: GDN with mixed gs=64 (in_proj_qkv) and gs=128 (in_proj_z/a/b).
        let l0 = format!("{p_model}layers.0.");
        push_hc(&mut tensors, &format!("{l0}attn_hyper_connection."), true, 20);
        let (qkv_vals, qkv_s, qkv_b) = push_quant(
            &mut tensors,
            &format!("{l0}linear_attn.in_proj_qkv"),
            &[conv_c],
            h,
            64,
            expert_bits,
            30,
        );
        let (z_vals, z_s, z_b) = push_quant(
            &mut tensors,
            &format!("{l0}linear_attn.in_proj_z"),
            &[dim_v],
            h,
            128,
            expert_bits,
            31,
        );
        let (_a_vals, a_s, a_b) = push_quant(
            &mut tensors,
            &format!("{l0}linear_attn.in_proj_a"),
            &[lv],
            h,
            128,
            expert_bits,
            32,
        );
        let (_b_vals, b_s, b_b) = push_quant(
            &mut tensors,
            &format!("{l0}linear_attn.in_proj_b"),
            &[lv],
            h,
            128,
            expert_bits,
            33,
        );
        push_bf16(
            &mut tensors,
            &format!("{l0}linear_attn.conv1d.weight"),
            &[conv_c, 1, conv_k],
            0.05,
        );
        push_bf16(&mut tensors, &format!("{l0}linear_attn.A_log"), &[lv], -1.0);
        push_bf16(&mut tensors, &format!("{l0}linear_attn.dt_bias"), &[lv], 0.1);
        push_bf16(&mut tensors, &format!("{l0}linear_attn.norm.weight"), &[lvd], 0.0);
        push_quant(
            &mut tensors,
            &format!("{l0}linear_attn.out_proj"),
            &[h],
            dim_v,
            64,
            expert_bits,
            34,
        );
        push_hc(&mut tensors, &format!("{l0}mlp_hyper_connection."), true, 40);
        push_ffn(&mut tensors, &l0, 50);

        // Layer 1: PLE + Full Attention.
        let l1 = format!("{p_model}layers.1.");
        let pp = format!("{l1}ple.");
        let mults: [i64; 3] = [101, 203, 307];
        let offs: Vec<i64> = (0..ple_heads as i64).map(|i| i * 2).collect();
        let vsizes: Vec<i64> = vec![2; ple_heads];
        tensors.push((
            format!("{pp}ple_embedding.layer_multipliers"),
            "I64",
            vec![3],
            mults.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
        tensors.push((
            format!("{pp}ple_embedding.ngram_heads_offsets"),
            "I64",
            vec![ple_heads],
            offs.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
        tensors.push((
            format!("{pp}ple_embedding.ngram_heads_vocab_sizes"),
            "I64",
            vec![ple_heads],
            vsizes.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
        push_bf16(
            &mut tensors,
            &format!("{pp}ple_embedding.ngram_embedding.weight_scale"),
            &[1],
            weight_scale,
        );
        for s in 0..ple_shards {
            push_quant(
                &mut tensors,
                &format!("{pp}ple_embedding.ngram_embedding.shards.{s}"),
                &[rows_per_shard],
                ple_head_dim,
                ple_gs,
                ple_bits,
                70 + s as u32,
            );
        }
        push_quant(
            &mut tensors,
            &format!("{pp}key_proj"),
            &[wide],
            h,
            64,
            expert_bits,
            80,
        );
        push_quant(
            &mut tensors,
            &format!("{pp}value_proj"),
            &[h],
            h,
            64,
            expert_bits,
            81,
        );
        push_bf16(&mut tensors, &format!("{pp}norm_key.weight"), &[wide], 0.0);
        push_bf16(&mut tensors, &format!("{pp}norm_query.weight"), &[wide], 0.0);
        push_bf16(&mut tensors, &format!("{pp}norm_conv.weight"), &[wide], 0.0);
        push_bf16(&mut tensors, &format!("{pp}conv1d.weight"), &[wide, 1, 4], 0.05);
        push_hc(&mut tensors, &format!("{l1}attn_hyper_connection."), true, 90);
        push_attn(&mut tensors, &l1, 100);
        push_hc(&mut tensors, &format!("{l1}mlp_hyper_connection."), true, 110);
        push_ffn(&mut tensors, &l1, 120);

        // MTP layer 0.
        push_bf16(&mut tensors, "mtp.pre_fc_norm_embedding.weight", &[h], 0.0);
        push_bf16(&mut tensors, "mtp.pre_fc_norm_hidden.weight", &[wide], 0.0);
        push_quant(&mut tensors, "mtp.fc_embedding", &[h], h, 64, expert_bits, 130);
        push_quant(&mut tensors, "mtp.fc_hidden", &[h], h, 64, expert_bits, 131);
        push_hc(&mut tensors, "mtp.layers.0.attn_hyper_connection.", true, 140);
        push_attn(&mut tensors, "mtp.layers.0.", 150);
        push_hc(&mut tensors, "mtp.layers.0.mlp_hyper_connection.", true, 160);
        push_ffn(&mut tensors, "mtp.layers.0.", 170);
        push_hc(&mut tensors, "mtp.hyper_connection_mixer.", false, 180);

        // Vision tower tensor (must be skipped cleanly).
        push_bf16(&mut tensors, "vision_tower.patch_embed.proj.weight", &[4, 4], 0.5);

        write_safetensors(&dir.join("model.safetensors"), &tensors);

        let ckpt = Checkpoint::open(&dir).expect("open synthetic ckpt");
        let loader = Loader::new(
            &ctx,
            ckpt,
            cfg.quantization,
            OMLX_SKIP_PREFIXES,
            Box::new(|_| 4),
        )
        .with_inferred_bits();

        let _embed = loader.linear(&[&format!("{p_model}embed_tokens")], h).unwrap();
        let lm_head = loader.linear(&[OMLX_LM_HEAD], h).unwrap();
        let _final_hc =
            load_hc(&loader, &format!("{p_model}hyper_connection_mixer."), &cfg, false)
                .unwrap();

        let _l0_ahc =
            load_hc(&loader, &format!("{l0}attn_hyper_connection."), &cfg, true)
                .unwrap();
        let gdn = load_gdn(&loader, &l0, &cfg).unwrap();
        let _l0_mhc =
            load_hc(&loader, &format!("{l0}mlp_hyper_connection."), &cfg, true)
                .unwrap();
        let l0_ffn = load_ffn(&loader, &l0, &cfg, None).unwrap();

        let ple_res = load_ple(
            &loader,
            &l1,
            cfg.checkpoint_layout,
            cfg.hidden_size,
            cfg.hc_width(),
            cfg.ple.as_mut().unwrap(),
            NgramStorage::Paged,
        );
        if expect_err {
            assert!(ple_res.is_err(), "non-1.0 weight_scale must fail");
            let _ = std::fs::remove_dir_all(&dir);
            continue;
        }
        let ple_w = ple_res.unwrap();
        let _l1_ahc =
            load_hc(&loader, &format!("{l1}attn_hyper_connection."), &cfg, true)
                .unwrap();
        let attn = load_attn(&loader, &l1, &cfg).unwrap();
        let _l1_mhc =
            load_hc(&loader, &format!("{l1}mlp_hyper_connection."), &cfg, true)
                .unwrap();
        let _l1_ffn = load_ffn(&loader, &l1, &cfg, None).unwrap();
        let mtp = load_mtp(&loader, &cfg).unwrap();
        loader.finish().expect("zero unconsumed tensors");

        // Verify BF16 router gate loaded as GgufLinear(Bf16).
        let router = l0_ffn.gate.gguf().expect("bf16 router is GgufLinear");
        assert_eq!(router.parts.len(), 1);
        assert_eq!(router.parts[0].ty, GgmlType::Bf16);
        assert_eq!((router.parts[0].rows, router.parts[0].cols), (e, h));
        assert!(mtp.layer.ffn.gate.gguf().is_some());

        // Verify 6-bit -> 8-bit lm_head up-packing is bit-exact.
        let lm_q = lm_head.affine().unwrap();
        assert_eq!(lm_q.bits, 8);
        assert_eq!(lm_q.group_size, 64);
        assert_eq!(lm_q.codes.raw_bytes(), head_vals.as_slice());
        assert_eq!(
            lm_q.scales.raw_bytes(),
            bytemuck::cast_slice::<u16, u8>(&head_scales)
        );
        assert_eq!(
            lm_q.biases.raw_bytes(),
            bytemuck::cast_slice::<u16, u8>(&head_biases)
        );

        // Verify mixed gs=64/128 fusion in GDN in_proj is bit-exact.
        let ip = gdn.in_proj.affine().unwrap();
        assert_eq!(ip.group_size, 64);
        let z_scales_got: Vec<u16> =
            bytemuck::cast_slice(gdn.in_proj_z.affine().unwrap().scales.raw_bytes())
                .to_vec();
        let z_biases_got: Vec<u16> =
            bytemuck::cast_slice(gdn.in_proj_z.affine().unwrap().biases.raw_bytes())
                .to_vec();
        for row in 0..dim_v {
            assert_eq!(z_scales_got[row * 2], z_s[row]);
            assert_eq!(z_scales_got[row * 2 + 1], z_s[row]);
            assert_eq!(z_biases_got[row * 2], z_b[row]);
            assert_eq!(z_biases_got[row * 2 + 1], z_b[row]);
        }
        let qkv_scales_got: Vec<u16> =
            bytemuck::cast_slice(gdn.in_proj_qkv.affine().unwrap().scales.raw_bytes())
                .to_vec();
        assert_eq!(qkv_scales_got, qkv_s);
        let qkv_biases_got: Vec<u16> =
            bytemuck::cast_slice(gdn.in_proj_qkv.affine().unwrap().biases.raw_bytes())
                .to_vec();
        assert_eq!(qkv_biases_got, qkv_b);
        let _ = (qkv_vals, z_vals, a_s, a_b, b_s, b_b);

        // Verify attention mixed gs=64/128 fusion.
        assert_eq!(attn.qkv_proj.affine().unwrap().group_size, 64);

        // Verify PLE metadata and shard table bit width.
        let ple_cfg = cfg.ple.as_ref().unwrap();
        assert_eq!(ple_cfg.layer_multipliers, vec![101, 203, 307]);
        assert_eq!(
            ple_cfg.head_offsets,
            (0..ple_heads as u64).map(|i| i * 2).collect::<Vec<_>>()
        );
        assert_eq!(ple_cfg.head_vocab_sizes, vec![2; ple_heads]);
        assert_eq!(ple_cfg.padded_vocab_size, ple_shards * rows_per_shard);
        assert_eq!(ple_cfg.quantization.bits, ple_bits);
        let NgramTable::Paged(pt) = ple_w.table else { panic!("expected paged") };
        assert_eq!(pt.affine_bits(), Some(ple_bits));
        assert_eq!(pt.rows(), ple_shards * rows_per_shard);
        assert_eq!(pt.width(), ple_head_dim);
        let _ = bf16::from_f32(1.0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn quant_weights_in_features_mode_and_unpack_all_bits() {
    use crate::tensor::DType;
    use crate::weights::{QuantMode, infer_affine_bits, unpack_qbits_u32_row};
    let ctx = MetalContext::new().expect("metal context");
    for k in [128usize, 160usize] {
        for bits in [2usize, 3, 4, 5, 6, 8] {
            assert!((k * bits).is_multiple_of(32));
            let words = (k * bits) / 32;
            assert_eq!(infer_affine_bits(words, k), Some(bits), "k={k} bits={bits}");
            let w = QuantWeights {
                codes: Tensor::zeros(&ctx, &[4, words], DType::U32).unwrap(),
                scales: Tensor::zeros(&ctx, &[4, k / 32], DType::BF16).unwrap(),
                biases: Tensor::zeros(&ctx, &[4, k / 32], DType::BF16).unwrap(),
                group_size: 32,
                bits,
            };
            assert_eq!(w.in_features(), k, "k={k} bits={bits}");
            assert_eq!(w.out_features(), 4);
            assert_eq!(w.mode(), QuantMode::Affine);
            // Row stride for k=160, gs=32 is 5 BF16 scales (10 bytes), so
            // start_row=2 gives a 4-byte-aligned tensor view offset (20 bytes).
            let v = w.view_rows(2, 2).unwrap();
            assert_eq!((v.out_features(), v.in_features()), (2, k));
        }
    }
    assert_eq!(infer_affine_bits(0, 128), None);
    assert_eq!(infer_affine_bits(7, 128), None);

    // Block-FP mode inference from I8 scale tensor dtype + (bits, group_size).
    for (bits, gs, want) in [
        (8usize, 32usize, QuantMode::Mxfp8),
        (4usize, 16usize, QuantMode::Nvfp4),
        (4usize, 32usize, QuantMode::Mxfp4),
    ] {
        let words = (128 * bits) / 32;
        let w = QuantWeights {
            codes: Tensor::zeros(&ctx, &[4, words], DType::U32).unwrap(),
            scales: Tensor::zeros(&ctx, &[4, 128 / gs], DType::I8).unwrap(),
            biases: Tensor::zeros(&ctx, &[4, 0], DType::BF16).unwrap(),
            group_size: gs,
            bits,
        };
        assert_eq!(w.mode(), want);
        assert_eq!(w.in_features(), 128);
        let v = w.view_rows(2, 2).unwrap();
        assert_eq!(v.out_features(), 2);
        assert_eq!(v.biases.numel(), 0);
    }

    // Verify generic LSB-first unpacker matches unpack_q6_to_q8_bytes exactly.
    let k = 160usize;
    let rows = 3usize;
    let words = (k * 6) / 32;
    let packed: Vec<u32> = (0..rows * words)
        .map(|i| (i as u32).wrapping_mul(0x9E3779B9) ^ 0xA5A5_5A5A)
        .collect();
    let mut dst = vec![0u8; rows * k];
    crate::weights::unpack_q6_to_q8_bytes(
        bytemuck::cast_slice(&packed),
        &mut dst,
        rows,
        k,
    )
    .unwrap();
    for r in 0..rows {
        let unpacked = unpack_qbits_u32_row(&packed[r * words..(r + 1) * words], k, 6);
        let want: Vec<u32> =
            dst[r * k..(r + 1) * k].iter().map(|&b| u32::from(b)).collect();
        assert_eq!(unpacked, want, "row {r}");
    }
}

#[test]
fn loader_loads_mxfp8_and_native_q6_tensors() {
    use crate::qwen4exp::config::QuantizationConfig;
    use crate::weights::QuantMode;
    use half::bf16;
    let ctx = MetalContext::new().expect("metal context");
    let dir =
        std::env::temp_dir().join(format!("lily-mxfp8-q6-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let (rows, k) = (8usize, 128usize);
    let w_bytes: Vec<u8> = (0..rows * k).map(|i| (i * 37 + 11) as u8).collect();
    let s_bytes: Vec<u8> = (0..rows * (k / 32)).map(|i| (120 + i) as u8).collect();
    let q6_words = (k * 6) / 32;
    let q6_codes: Vec<u8> = bytemuck::cast_slice(
        &(0..rows * q6_words).map(|i| (i as u32) * 13 + 7).collect::<Vec<_>>(),
    )
    .to_vec();
    let q6_scales: Vec<u8> =
        bytemuck::cast_slice(&vec![bf16::from_f32(0.01).to_bits(); rows * (k / 32)])
            .to_vec();
    let q6_biases: Vec<u8> =
        bytemuck::cast_slice(&vec![bf16::from_f32(-0.1).to_bits(); rows * (k / 32)])
            .to_vec();

    let tensors = vec![
        ("mx_u8.weight".to_string(), "U8", vec![rows, k], w_bytes.clone()),
        ("mx_u8.scales".to_string(), "U8", vec![rows, k / 32], s_bytes.clone()),
        ("mx_u32.weight".to_string(), "U32", vec![rows, k / 4], w_bytes.clone()),
        ("mx_u32.scales".to_string(), "U8", vec![rows, k / 32], s_bytes.clone()),
        ("proj6.weight".to_string(), "U32", vec![rows, q6_words], q6_codes.clone()),
        ("proj6.scales".to_string(), "BF16", vec![rows, k / 32], q6_scales.clone()),
        ("proj6.biases".to_string(), "BF16", vec![rows, k / 32], q6_biases.clone()),
    ];
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, dtype, shape, bytes) in &tensors {
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + bytes.len()],
            }),
        );
        offset += bytes.len();
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut file = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    use std::io::Write as _;
    file.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&header_bytes).unwrap();
    for (_, _, _, bytes) in &tensors {
        file.write_all(bytes).unwrap();
    }
    drop(file);

    let ckpt = Checkpoint::open(&dir).unwrap();
    let loader = Loader::new(
        &ctx,
        ckpt,
        QuantizationConfig { bits: 4, group_size: 64 },
        &[],
        Box::new(|_| 8),
    )
    .with_inferred_bits()
    .with_native_ext_bits();

    for name in ["mx_u8", "mx_u32"] {
        let w = loader.linear(&[name], k).unwrap();
        let q = w.affine().unwrap();
        assert_eq!(q.mode(), QuantMode::Mxfp8, "{name}");
        assert_eq!((q.bits, q.group_size), (8, 32), "{name}");
        assert_eq!((q.out_features(), q.in_features()), (rows, k), "{name}");
        assert_eq!(q.codes.raw_bytes(), w_bytes.as_slice(), "{name} codes");
        assert_eq!(q.scales.raw_bytes(), s_bytes.as_slice(), "{name} scales");
        assert_eq!(q.biases.numel(), 0, "{name} empty biases");
    }

    let p6 = loader.linear(&["proj6"], k).unwrap();
    let q6 = p6.affine().unwrap();
    assert_eq!(q6.mode(), QuantMode::Affine);
    assert_eq!((q6.bits, q6.group_size), (6, 32));
    assert_eq!((q6.out_features(), q6.in_features()), (rows, k));
    assert_eq!(q6.codes.raw_bytes(), q6_codes.as_slice());

    loader.finish().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
