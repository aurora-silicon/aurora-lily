//! Idle KV memory lent to the experts of a real checkpoint: a session that
//! borrows, grows and gives back computes what one without a loan does.

use super::*;

/// Less than a 2-bit checkpoint needs with all its experts resident.
const LIMIT: u64 = 10 << 30;

/// Half the experts. A slab planned from the limit leaves a session so little
/// that the prefill chunk the fit settles on decides whether a block fits.
/// With this one the rest of the limit is the session's, enough for blocks of
/// a 2-bit file beside any chunk.
const SLOTS: usize = 5120;

/// The checkpoint with its experts streamed and its draft head, one NVFP4
/// session of `max_seq` tokens planned within `limit` bytes.
fn load(limit: u64, max_seq: usize) -> (MetalContext, Qwen4ExpGraphExec) {
    let path = std::path::PathBuf::from(
        std::env::var("LILY_QWEN4_GGUF").expect("LILY_QWEN4_GGUF"),
    );
    let ctx = MetalContext::new().expect("GPU context");
    let gguf = Gguf::open(&path).expect("checkpoint");
    let spec = crate::graph_ir::engine::GraphModel::gguf_preset_spec(&gguf)
        .expect("preset")
        .expect("a Qwen4 GGUF");
    let options = crate::engine::LoadOptions {
        memory_limit: Some(limit),
        expert_slots: Some(SLOTS),
        mtp_drafts: 5,
        session_checkpoints: Some(1),
        cached_states: CachedStates::Int8,
        kv_format: KvFormat::Nvfp4,
        session_context: Some(crate::engine::memory::SessionContext {
            max_seq,
            checkpoints: 1,
            kv_format: KvFormat::Nvfp4,
        }),
        vision: crate::engine::VisionMode::Off,
        ..Default::default()
    };
    let exec =
        Qwen4ExpGraphExec::load_gguf_for_options(&ctx, &gguf, &spec, max_seq, &options)
            .expect("model");
    (ctx, exec)
}

/// Takes all but 16 MiB of what is free beside the blocks lent, so that KV
/// caches need one of them back.
fn fill_beside_blocks(ctx: &MetalContext, lender: &ExpertLender) -> Vec<Tensor> {
    const STEP: usize = 16 << 20;
    let before = lender.lent_bytes();
    assert!(before > 0, "nothing lent");
    let mut fill = Vec::new();
    while lender.lent_bytes() == before {
        lender.make_room(ctx, STEP as u64).expect("make room");
        fill.push(Tensor::uninit(ctx, &[STEP], DType::I8).expect("fill"));
    }
    fill.pop();
    lender.lend(ctx, 0).expect("lend");
    assert_eq!(lender.lent_bytes(), before);
    fill
}

/// One prompt and a few decoded tokens on each side of a growth step, once with
/// blocks lent and taken back for the growth, once without any.
#[test]
#[ignore = "requires LILY_QWEN4_GGUF pointing to a 2-bit Qwen4-35B-A3B GGUF"]
fn a_session_with_lent_layers_grows_and_computes_the_same_bits() {
    crate::instance::acquire().expect("one model at a time");
    let (ctx, exec) = load(LIMIT, 131_072);
    let cache = exec.expert_cache.as_ref().expect("the experts must stream");
    let lender = cache.lender().expect("a lender").clone();
    let mut scratch = exec.new_batch_scratch(&ctx, exec.context_cap).expect("scratch");

    let len = CAPACITY_STEP - 2;
    let tokens: Vec<u32> =
        (0..len as u32).map(|i| 1000 + i.wrapping_mul(7919) % 50_000).collect();
    let mut run = |lend: bool| {
        let mut state = exec.new_state(&ctx, len).expect("state");
        if !lend {
            lender.make_room(&ctx, u64::MAX >> 1).expect("reclaim");
            state.lender = None;
        }
        let first = exec
            .prefill(&ctx, &mut state, &mut scratch, &tokens, true)
            .expect("prefill")
            .expect("logits");
        assert_eq!(state.capacity, CAPACITY_STEP);
        let before = lender.lent_bytes();
        assert_eq!(before > 0, lend);
        let filler = lend.then(|| fill_beside_blocks(&ctx, &lender));
        let before = lender.lent_bytes();
        let mut out = vec![first];
        for token in 11..17 {
            let logits = exec.decode_step(&ctx, &mut state, &mut scratch, token);
            out.push(logits.expect("decode"));
        }
        assert_eq!(state.capacity, 2 * CAPACITY_STEP);
        drop(filler);
        let taken = before - lender.lent_bytes();
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        (out.into_iter().map(bits).collect::<Vec<_>>(), taken)
    };
    let (lent, taken) = run(true);
    let (plain, _) = run(false);
    let (again, _) = run(true);
    assert!(taken > 0, "growing took no block back");
    assert!(lent == plain, "a lent layer changed the logits");
    assert!(again == plain, "a layer lent again changed the logits");
}

/// The room asked for before a wide copy burst covers what its scratch grows by.
#[test]
fn room_for_a_wide_burst_covers_its_scratch() {
    let json = include_bytes!("../../goldens/qwen4exp_config_l4_vision.json");
    let cfg = Qwen4ExpConfig::from_json(json).expect("fixture parses");
    let ctx = MetalContext::new().expect("GPU context");
    let mut scratch = SpecScratch::new(&ctx, &cfg, MAX_DRAFTS).expect("scratch");
    let rows = COPY_VERIFY_MAX + 1;
    let room = rows * scratch.row_bytes() as usize;
    let before = ctx.current_allocated();
    assert!(scratch.ensure_rows(&ctx, &cfg, rows).expect("grow"));
    let grown = ctx.current_allocated() - before;
    assert!((grown..grown + grown / 4).contains(&room), "{room} for {grown}");
}

/// Two sessions with a checkpoint each and the scratch of a wide copy burst, of
/// which the load planned one session and one checkpoint. With the memory beside
/// the blocks taken, they need one back. While a layer has a block, what is
/// allocated stays within the limit.
#[test]
#[ignore = "requires LILY_QWEN4_GGUF pointing to a 2-bit Qwen4-35B-A3B GGUF"]
fn sessions_checkpoints_and_scratch_take_blocks_back_within_the_limit() {
    crate::instance::acquire().expect("one model at a time");
    let (ctx, exec) = load(LIMIT, 131_072);
    let lender = exec.expert_cache.as_ref().and_then(ExpertCache::lender);
    let lender = lender.expect("a lender").clone();
    let mut scratch = exec.new_batch_scratch(&ctx, exec.context_cap).expect("scratch");
    let within = |what: &str| {
        let (used, lent) = (ctx.current_allocated() as u64, lender.lent_bytes());
        assert!(lent == 0 || used <= LIMIT, "{what}: {used} with {lent} lent");
    };
    let (mut kept, mut filler, mut lent) = (Vec::new(), Vec::new(), 0);
    for session in 0..2 {
        let mut state = exec.new_state(&ctx, 16).expect("state");
        within("a session");
        exec.prefill(&ctx, &mut state, &mut scratch, &[11, 12, 13], true)
            .expect("prefill");
        within("a prefill");
        if session == 0 {
            filler = fill_beside_blocks(&ctx, &lender);
            lent = lender.lent_bytes();
            within("the filler");
        }
        let checkpoint = state.snapshot(&ctx).expect("checkpoint");
        within("a checkpoint");
        let rows = exec.max_verify_drafts() + 1;
        scratch
            .scratch
            .ensure_spec_rows(&ctx, &exec, &mut state, rows)
            .expect("wide scratch");
        within("wide scratch");
        let logits = exec.decode_step(&ctx, &mut state, &mut scratch, 14);
        assert!(logits.expect("decode").iter().all(|x| x.is_finite()));
        kept.push((state, checkpoint));
    }
    assert!(lender.lent_bytes() < lent, "no block was taken back");
    drop(filler);
}

/// The KV caches grow step by step to the longest context of the load. What is
/// allocated stays within the limit, a token decodes at the end, and the next
/// session has as many layers lent as the first had.
#[test]
#[ignore = "requires LILY_QWEN4_GGUF pointing to a 2-bit Qwen4-35B-A3B GGUF"]
fn the_kv_caches_grow_to_the_longest_context_within_the_limit() {
    crate::instance::acquire().expect("one model at a time");
    let (ctx, exec) = load(LIMIT, 262_144);
    let longest = exec.context_cap;
    let lender = exec.expert_cache.as_ref().and_then(ExpertCache::lender);
    let lender = lender.expect("a lender").clone();
    let mut scratch = exec.new_batch_scratch(&ctx, longest).expect("scratch");
    let start = |scratch: &mut Qwen4ExpGraphBatchScratch| {
        let mut state = exec.new_state(&ctx, 16).expect("state");
        exec.prefill(&ctx, &mut state, scratch, &[11, 12, 13], true).expect("prefill");
        (state, lender.lent_bytes())
    };
    let (mut state, first) = start(&mut scratch);
    assert!(first > 0, "nothing lent to a new session of {longest} tokens");
    let mut lent = first;
    for tokens in (CAPACITY_STEP..longest).step_by(CAPACITY_STEP).chain([longest]) {
        state.ensure_capacity(&ctx, tokens).expect("grow");
        assert!(ctx.current_allocated() as u64 <= LIMIT, "at {tokens} tokens");
        assert!(lender.lent_bytes() <= lent, "growing lends nothing");
        lent = lender.lent_bytes();
    }
    assert_eq!(state.capacity, longest);
    assert_eq!(lent, 0);
    let logits = exec.decode_step(&ctx, &mut state, &mut scratch, 14);
    assert!(logits.expect("decode").iter().all(|x| x.is_finite()));
    drop(state);
    assert_eq!(start(&mut scratch).1, first);
}
