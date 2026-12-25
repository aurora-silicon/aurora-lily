const TEST_SOURCE: &str = "";

/// One GDN decode step over all v-heads. `state` is fp32 `[H, 128, 128]` and
/// is updated in place; `a_log`/`w` in the checkpoint are f32, everything
/// else bf16. GVA: q/k carry `num_k_heads` heads; v-head `h` uses q/k head
/// `h / (H / num_k_heads)`.
#[allow(clippy::too_many_arguments)]
fn gdn_step(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    a: &Tensor,
    b: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    state: &Tensor,
    out: &Tensor,
    scale: f32,
    num_k_heads: usize,
) -> Result<()> {
    let num_heads = a.numel();
    let dim = GDN_HEAD_DIM;
    ensure!(
        num_k_heads > 0 && num_heads.is_multiple_of(num_k_heads),
        "v-heads {num_heads} not a multiple of k-heads {num_k_heads}"
    );
    let vpk = num_heads / num_k_heads;
    for (name, t, len) in [
        ("q", q, num_k_heads * dim),
        ("k", k, num_k_heads * dim),
        ("v", v, num_heads * dim),
        ("b", b, num_heads),
        ("dt_bias", dt_bias, num_heads),
        ("out", out, num_heads * dim),
    ] {
        ensure!(t.numel() == len, "{name} numel {} != {len}", t.numel());
        ensure!(t.dtype() == DType::BF16, "{name} must be BF16");
    }
    ensure!(
        a_log.numel() == num_heads && a_log.dtype() == DType::F32,
        "a_log must be F32 [H]"
    );
    ensure!(state.numel() == num_heads * dim * dim, "state must be [H, {dim}, {dim}]");
    ensure!(state.dtype() == DType::F32, "GDN state must be F32");
    let pipeline = ctx.pipeline("gdn_step", TEST_SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[
            q.binding(),
            k.binding(),
            v.binding(),
            a.binding(),
            b.binding(),
            a_log.binding(),
            dt_bias.binding(),
            state.binding(),
            out.binding(),
        ],
        &[&scale.to_ne_bytes(), &u32_bytes(vpk)],
        Grid::Threadgroups { groups: (num_heads, 1, 1), threadgroup: (dim, 1, 1) },
    )
}

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::cpu_ref;

fn random_vec(rng: &mut StdRng, len: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..len).map(|_| rng.gen_range(lo..hi)).collect()
}

/// Checks blockwise and sequential CPU recurrence across block boundaries.
#[test]
fn gdn_blockwise_matches_sequential_reference() {
    let mut rng = StdRng::seed_from_u64(9);
    let (dim, tokens) = (32, 45);
    let q = random_vec(&mut rng, tokens * dim, -1.0, 1.0);
    let k = random_vec(&mut rng, tokens * dim, -1.0, 1.0);
    let v = random_vec(&mut rng, tokens * dim, -1.0, 1.0);
    let decay = random_vec(&mut rng, tokens, 0.05, 0.995);
    let beta = random_vec(&mut rng, tokens, 0.05, 0.95);
    let scale = 1.0 / (dim as f32).sqrt();

    let mut st_seq = vec![0.0f32; dim * dim];
    let mut out_seq = Vec::with_capacity(tokens * dim);
    for t in 0..tokens {
        out_seq.extend(cpu_ref::gdn_step(
            &q[t * dim..(t + 1) * dim],
            &k[t * dim..(t + 1) * dim],
            &v[t * dim..(t + 1) * dim],
            &mut st_seq,
            &decay[t..t + 1],
            &beta[t..t + 1],
            scale,
            1,
            1,
            dim,
            dim,
        ));
    }

    for block in [1, 16, 64] {
        let mut st = vec![0.0f32; dim * dim];
        let out = cpu_ref::gdn_blockwise(
            &q, &k, &v, &mut st, &decay, &beta, scale, dim, block,
        );
        cpu_ref::assert_close(&out, &out_seq, 2e-3, 2e-3);
        cpu_ref::assert_close(&st, &st_seq, 2e-3, 2e-3);
    }
}

#[test]
fn gdn_step_matches_cpu_over_sequence() {
    let ctx = MetalContext::new().expect("metal context");
    let dim = GDN_HEAD_DIM;
    let scale = 1.0 / (dim as f32).sqrt();
    let steps = 64;

    // nk == nv, plus GVA layouts (v-heads a multiple of k-heads), including
    // the 1:3 ratio the Qwen3.8-Flash-Next checkpoint uses (16 key heads,
    // 48 value heads).
    for (seed, hk, h) in [(10, 4, 4), (20, 2, 4), (21, 4, 8), (22, 2, 6)] {
        let mut rng = StdRng::seed_from_u64(seed);
        let a_log = random_vec(&mut rng, h, -2.0, 0.5);
        let dt_bias = random_vec(&mut rng, h, -0.5, 0.5);
        let t_a_log = Tensor::from_f32(&ctx, &a_log, &[h]).expect("a_log");
        let t_dt_bias =
            Tensor::from_f32_as_bf16(&ctx, &dt_bias, &[h]).expect("dt_bias");
        let t_state = Tensor::zeros(&ctx, &[h, dim, dim], DType::F32).expect("state");
        let mut ref_state = vec![0.0f32; h * dim * dim];

        for step in 0..steps {
            let q = random_vec(&mut rng, hk * dim, -1.0, 1.0);
            let k = random_vec(&mut rng, hk * dim, -1.0, 1.0);
            let v = random_vec(&mut rng, h * dim, -1.0, 1.0);
            let a = random_vec(&mut rng, h, -1.0, 1.0);
            let b = random_vec(&mut rng, h, -1.0, 1.0);

            let tq = Tensor::from_f32_as_bf16(&ctx, &q, &[hk, dim]).expect("q");
            let tk = Tensor::from_f32_as_bf16(&ctx, &k, &[hk, dim]).expect("k");
            let tv = Tensor::from_f32_as_bf16(&ctx, &v, &[h, dim]).expect("v");
            let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[h]).expect("a");
            let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[h]).expect("b");
            let out = Tensor::zeros(&ctx, &[h, dim], DType::BF16).expect("out");

            let pass = ctx.begin().expect("pass");
            gdn_step(
                &ctx, &pass, &tq, &tk, &tv, &ta, &tb, &t_a_log, &t_dt_bias, &t_state,
                &out, scale, hk,
            )
            .expect("gdn_step");
            pass.commit_wait().expect("commit");

            let (decay, beta) = cpu_ref::gdn_gates(
                &a_log,
                &cpu_ref::round_bf16(&a),
                &cpu_ref::round_bf16(&dt_bias),
                &cpu_ref::round_bf16(&b),
            );
            let expected = cpu_ref::gdn_step(
                &cpu_ref::round_bf16(&q),
                &cpu_ref::round_bf16(&k),
                &cpu_ref::round_bf16(&v),
                &mut ref_state,
                &decay,
                &beta,
                scale,
                h,
                hk,
                dim,
                dim,
            );

            let actual = out.to_f32().expect("read out");
            cpu_ref::assert_close(&actual, &expected, 2e-2, 2e-2);
            // The state is fp32 on both sides; only op order differs, so
            // drift across a long sequence must stay tiny.
            if step == steps - 1 {
                let state_actual = t_state.to_f32().expect("read state");
                cpu_ref::assert_close(&state_actual, &ref_state, 5e-3, 5e-3);
            }
        }
    }
}

#[test]
fn gdn_prefill_matches_looped_step() {
    let ctx = MetalContext::new().expect("metal context");
    let dim = GDN_HEAD_DIM;
    let scale = 1.0 / (dim as f32).sqrt();
    let m = 33;

    for (seed, hk, h) in [(13, 4, 4), (23, 2, 4)] {
        let mut rng = StdRng::seed_from_u64(seed);
        let c = (2 * hk + h) * dim;

        let a_log = random_vec(&mut rng, h, -2.0, 0.5);
        let dt_bias = random_vec(&mut rng, h, -0.5, 0.5);
        let qkv = random_vec(&mut rng, m * c, -1.0, 1.0);
        let a = random_vec(&mut rng, m * h, -1.0, 1.0);
        let b = random_vec(&mut rng, m * h, -1.0, 1.0);

        let t_a_log = Tensor::from_f32(&ctx, &a_log, &[h]).expect("a_log");
        let t_dt_bias =
            Tensor::from_f32_as_bf16(&ctx, &dt_bias, &[h]).expect("dt_bias");
        let t_qkv = Tensor::from_f32_as_bf16(&ctx, &qkv, &[m, c]).expect("qkv");
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, h]).expect("a");
        let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).expect("b");
        let t_state = Tensor::zeros(&ctx, &[h, dim, dim], DType::F32).expect("state");
        let out = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).expect("out");

        // The default route is the register scan and needs staging.
        let st = staging_tensors(&ctx, m, hk, h);
        let staging = st.staging();
        let pass = ctx.begin().expect("pass");
        gdn_prefill(
            &ctx, &pass, &t_qkv, &ta, &tb, &t_a_log, &t_dt_bias, &staging, &t_state,
            &out, scale, hk,
        )
        .expect("gdn_prefill");
        pass.commit_wait().expect("commit");

        // Reference: the single-token step looped over the sequence.
        let (rqkv, ra, rb) = (
            cpu_ref::round_bf16(&qkv),
            cpu_ref::round_bf16(&a),
            cpu_ref::round_bf16(&b),
        );
        let rdt = cpu_ref::round_bf16(&dt_bias);
        let mut ref_state = vec![0.0f32; h * dim * dim];
        let mut expected = Vec::new();
        for t in 0..m {
            let row = &rqkv[t * c..(t + 1) * c];
            let (decay, beta) = cpu_ref::gdn_gates(
                &a_log,
                &ra[t * h..(t + 1) * h],
                &rdt,
                &rb[t * h..(t + 1) * h],
            );
            expected.extend(cpu_ref::gdn_step(
                &row[..hk * dim],
                &row[hk * dim..2 * hk * dim],
                &row[2 * hk * dim..],
                &mut ref_state,
                &decay,
                &beta,
                scale,
                h,
                hk,
                dim,
                dim,
            ));
        }
        cpu_ref::assert_close(&out.to_f32().expect("read"), &expected, 2e-2, 2e-2);
        cpu_ref::assert_close(
            &t_state.to_f32().expect("state"),
            &ref_state,
            5e-3,
            5e-3,
        );
    }
}

#[test]
fn gdn_prefill_nonzero_state_matches_looped_step() {
    // Cover nonzero-state resume across tail and multi-block lengths.
    let ctx = MetalContext::new().expect("metal context");
    let dim = GDN_HEAD_DIM;
    let scale = 1.0 / (dim as f32).sqrt();

    for (seed, hk, h, m) in
        [(31, 2, 4, 7), (33, 4, 4, 16), (35, 4, 4, 33), (39, 2, 4, 64)]
    {
        let mut rng = StdRng::seed_from_u64(seed);
        let c = (2 * hk + h) * dim;

        let a_log = random_vec(&mut rng, h, -2.0, 0.5);
        let dt_bias = random_vec(&mut rng, h, -0.5, 0.5);
        let qkv = random_vec(&mut rng, m * c, -1.0, 1.0);
        let a = random_vec(&mut rng, m * h, -1.0, 1.0);
        let b = random_vec(&mut rng, m * h, -1.0, 1.0);
        let init_state = random_vec(&mut rng, h * dim * dim, -0.5, 0.5);

        let t_a_log = Tensor::from_f32(&ctx, &a_log, &[h]).expect("a_log");
        let t_dt_bias =
            Tensor::from_f32_as_bf16(&ctx, &dt_bias, &[h]).expect("dt_bias");
        let t_qkv = Tensor::from_f32_as_bf16(&ctx, &qkv, &[m, c]).expect("qkv");
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, h]).expect("a");
        let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).expect("b");
        let t_state =
            Tensor::from_f32(&ctx, &init_state, &[h, dim, dim]).expect("state");
        let out = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).expect("out");

        // The default route is the register scan and needs staging.
        let st = staging_tensors(&ctx, m, hk, h);
        let staging = st.staging();
        let pass = ctx.begin().expect("pass");
        gdn_prefill(
            &ctx, &pass, &t_qkv, &ta, &tb, &t_a_log, &t_dt_bias, &staging, &t_state,
            &out, scale, hk,
        )
        .expect("gdn_prefill");
        pass.commit_wait().expect("commit");

        let (rqkv, ra, rb) = (
            cpu_ref::round_bf16(&qkv),
            cpu_ref::round_bf16(&a),
            cpu_ref::round_bf16(&b),
        );
        let rdt = cpu_ref::round_bf16(&dt_bias);
        let mut ref_state = init_state.clone();
        let mut expected = Vec::new();
        for t in 0..m {
            let row = &rqkv[t * c..(t + 1) * c];
            let (decay, beta) = cpu_ref::gdn_gates(
                &a_log,
                &ra[t * h..(t + 1) * h],
                &rdt,
                &rb[t * h..(t + 1) * h],
            );
            expected.extend(cpu_ref::gdn_step(
                &row[..hk * dim],
                &row[hk * dim..2 * hk * dim],
                &row[2 * hk * dim..],
                &mut ref_state,
                &decay,
                &beta,
                scale,
                h,
                hk,
                dim,
                dim,
            ));
        }
        cpu_ref::assert_close(&out.to_f32().expect("read"), &expected, 2e-2, 2e-2);
        cpu_ref::assert_close(
            &t_state.to_f32().expect("state"),
            &ref_state,
            5e-3,
            5e-3,
        );
    }
}

/// Fresh regscan staging tensors for one chunk shape (the default route
/// needs them, like the production per-chunk scratch views).
fn staging_tensors(
    ctx: &MetalContext,
    m: usize,
    hk: usize,
    h: usize,
) -> StagingTensors {
    let [w, u, p, g] = gdn_chunk_staging_shapes(m, h);
    StagingTensors {
        qk_norm: Tensor::zeros(ctx, &[m, 2 * hk * GDN_HEAD_DIM], DType::BF16)
            .expect("qk_norm"),
        decay: Tensor::zeros(ctx, &[m, h], DType::F32).expect("decay"),
        beta: Tensor::zeros(ctx, &[m, h], DType::F32).expect("beta"),
        w: Tensor::zeros(ctx, &w.0, w.1).expect("w"),
        u: Tensor::zeros(ctx, &u.0, u.1).expect("u"),
        p: Tensor::zeros(ctx, &p.0, p.1).expect("p"),
        g: Tensor::zeros(ctx, &g.0, g.1).expect("g"),
    }
}

/// Owned staging for both scans; `staging()` borrows it the way the model's
/// scratch does.
struct StagingTensors {
    qk_norm: Tensor,
    decay: Tensor,
    beta: Tensor,
    w: Tensor,
    u: Tensor,
    p: Tensor,
    g: Tensor,
}

impl StagingTensors {
    fn staging(&self) -> GdnRegscanStaging<'_> {
        GdnRegscanStaging {
            qk_norm: &self.qk_norm,
            decay: &self.decay,
            beta: &self.beta,
            chunk: Some(GdnChunkStaging {
                w: &self.w,
                u: &self.u,
                p: &self.p,
                g: &self.g,
            }),
        }
    }
}

#[test]
fn gdn_regscan_staging_stages_match_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(40);
    let (m, hk, h, dim) = (7, 2, 4, GDN_HEAD_DIM);
    let c = (2 * hk + h) * dim;
    let scale = 1.0 / (dim as f32).sqrt();
    let qkv = random_vec(&mut rng, m * c, -1.0, 1.0);
    let a = random_vec(&mut rng, m * h, -1.0, 1.0);
    let b = random_vec(&mut rng, m * h, -1.0, 1.0);
    let a_log = random_vec(&mut rng, h, -2.0, 0.5);
    let dt_bias = random_vec(&mut rng, h, -0.5, 0.5);

    let t_qkv = Tensor::from_f32_as_bf16(&ctx, &qkv, &[m, c]).expect("qkv");
    let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, h]).expect("a");
    let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).expect("b");
    let t_a_log = Tensor::from_f32(&ctx, &a_log, &[h]).expect("a_log");
    let t_dt_bias = Tensor::from_f32_as_bf16(&ctx, &dt_bias, &[h]).expect("dt_bias");
    let st = staging_tensors(&ctx, m, hk, h);

    let pass = ctx.begin().expect("pass");
    gdn_qk_l2norm(&ctx, &pass, &t_qkv, &st.qk_norm, scale, hk, h)
        .expect("gdn_qk_l2norm");
    gdn_gates(&ctx, &pass, &ta, &tb, &t_a_log, &t_dt_bias, &st.decay, &st.beta)
        .expect("gdn_gates");
    pass.commit_wait().expect("commit");

    let rounded_qkv = cpu_ref::round_bf16(&qkv);
    let mut expected_qk = vec![0.0f32; m * 2 * hk * dim];
    for token in 0..m {
        let row = &rounded_qkv[token * c..(token + 1) * c];
        let out_row = token * 2 * hk * dim;
        for head in 0..hk {
            let mut q = row[head * dim..(head + 1) * dim].to_vec();
            let mut k = row[(hk + head) * dim..(hk + head + 1) * dim].to_vec();
            cpu_ref::l2_normalize(&mut q);
            cpu_ref::l2_normalize(&mut k);
            for value in &mut q {
                *value *= scale;
            }
            expected_qk[out_row + head * dim..out_row + (head + 1) * dim]
                .copy_from_slice(&q);
            expected_qk[out_row + (hk + head) * dim..out_row + (hk + head + 1) * dim]
                .copy_from_slice(&k);
        }
    }
    let expected_qk = cpu_ref::round_bf16(&expected_qk);
    cpu_ref::assert_close(
        &st.qk_norm.to_f32().expect("read qk_norm"),
        &expected_qk,
        2e-2,
        2e-2,
    );

    let (rounded_a, rounded_b, rounded_dt_bias) = (
        cpu_ref::round_bf16(&a),
        cpu_ref::round_bf16(&b),
        cpu_ref::round_bf16(&dt_bias),
    );
    let mut expected_decay = Vec::with_capacity(m * h);
    let mut expected_beta = Vec::with_capacity(m * h);
    for token in 0..m {
        let (token_decay, token_beta) = cpu_ref::gdn_gates(
            &a_log,
            &rounded_a[token * h..(token + 1) * h],
            &rounded_dt_bias,
            &rounded_b[token * h..(token + 1) * h],
        );
        expected_decay.extend(token_decay);
        expected_beta.extend(token_beta);
    }
    cpu_ref::assert_close(
        &st.decay.to_f32().expect("read decay"),
        &expected_decay,
        1e-5,
        1e-5,
    );
    cpu_ref::assert_close(
        &st.beta.to_f32().expect("read beta"),
        &expected_beta,
        1e-5,
        1e-5,
    );
}

/// One regscan prefill dispatch over host data; returns (out, state).
/// Staging tensors are allocated per call, like the production per-chunk
/// scratch views.
#[allow(clippy::too_many_arguments)]
fn run_regscan(
    ctx: &MetalContext,
    qkv: &[f32],
    a: &[f32],
    b: &[f32],
    a_log: &Tensor,
    dt_bias: &Tensor,
    state: &Tensor,
    scale: f32,
    hk: usize,
    h: usize,
    name: &str,
) -> (Vec<f32>, Vec<f32>) {
    let dim = GDN_HEAD_DIM;
    let m = a.len() / h;
    let c = (2 * hk + h) * dim;
    let t_qkv = Tensor::from_f32_as_bf16(ctx, qkv, &[m, c]).expect("qkv");
    let ta = Tensor::from_f32_as_bf16(ctx, a, &[m, h]).expect("a");
    let tb = Tensor::from_f32_as_bf16(ctx, b, &[m, h]).expect("b");
    let st = staging_tensors(ctx, m, hk, h);
    let staging = st.staging();
    let out = Tensor::zeros(ctx, &[m, h, dim], DType::BF16).expect("out");

    let pass = ctx.begin().expect("pass");
    gdn_prefill_scan_named(
        ctx, &pass, &t_qkv, &ta, &tb, a_log, dt_bias, &staging, state, &out, scale, hk,
        None, name,
    )
    .expect("gdn_prefill");
    pass.commit_wait().expect("commit");
    (out.to_f32().expect("read out"), state.to_f32().expect("read state"))
}

#[test]
fn gdn_prefill_regscan_rejects_bf16_state() {
    let ctx = MetalContext::new().expect("metal context");
    let (m, hk, h, dim) = (1, 1, 1, GDN_HEAD_DIM);
    let qkv = Tensor::zeros(&ctx, &[m, (2 * hk + h) * dim], DType::BF16).expect("qkv");
    let a = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("a");
    let b = Tensor::zeros(&ctx, &[m, h], DType::BF16).expect("b");
    let a_log = Tensor::zeros(&ctx, &[h], DType::F32).expect("a_log");
    let dt_bias = Tensor::zeros(&ctx, &[h], DType::BF16).expect("dt_bias");
    let st = staging_tensors(&ctx, m, hk, h);
    let staging = st.staging();
    let state = Tensor::zeros(&ctx, &[h, dim, dim], DType::BF16).expect("state");
    let out = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).expect("out");
    let pass = ctx.begin().expect("pass");

    let err = gdn_prefill(
        &ctx, &pass, &qkv, &a, &b, &a_log, &dt_bias, &staging, &state, &out, 1.0, hk,
    )
    .expect_err("BF16 state must be rejected before dispatch");
    assert!(err.to_string().contains("state must be F32"), "unexpected error: {err:#}");
}

#[test]
fn gdn_fused_decode_f32_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let (steps, hk, h, dim) = (16usize, 1usize, 2usize, GDN_HEAD_DIM);
    let scale = 1.0 / (dim as f32).sqrt();
    let eps = 1e-6f32;
    let mut rng = StdRng::seed_from_u64(0xf32dec0de);
    let a_log = random_vec(&mut rng, h, -2.0, 0.5);
    let dt_bias = random_vec(&mut rng, h, -0.5, 0.5);
    let norm_w = random_vec(&mut rng, dim, 0.5, 1.5);
    let init_state = random_vec(&mut rng, h * dim * dim, -0.25, 0.25);
    let t_a_log = Tensor::from_f32(&ctx, &a_log, &[h]).expect("a_log");
    let t_dt_bias = Tensor::from_f32_as_bf16(&ctx, &dt_bias, &[h]).expect("dt_bias");
    let t_norm_w = Tensor::from_f32(&ctx, &norm_w, &[dim]).expect("norm_w");
    let t_state = Tensor::from_f32(&ctx, &init_state, &[h, dim, dim]).expect("state");
    let mut ref_state = init_state;

    for _ in 0..steps {
        let qkv = random_vec(&mut rng, (2 * hk + h) * dim, -1.0, 1.0);
        let a = random_vec(&mut rng, h, -1.0, 1.0);
        let b = random_vec(&mut rng, h, -1.0, 1.0);
        let z = random_vec(&mut rng, h * dim, -1.0, 1.0);
        let t_qkv =
            Tensor::from_f32_as_bf16(&ctx, &qkv, &[2 * hk + h, dim]).expect("qkv");
        let t_a = Tensor::from_f32_as_bf16(&ctx, &a, &[h]).expect("a");
        let t_b = Tensor::from_f32_as_bf16(&ctx, &b, &[h]).expect("b");
        let t_z = Tensor::from_f32_as_bf16(&ctx, &z, &[h, dim]).expect("z");
        let out = Tensor::zeros(&ctx, &[h, dim], DType::BF16).expect("out");
        let pass = ctx.begin().expect("pass");
        gdn_step_gated_fused(
            &ctx,
            &pass,
            &t_qkv,
            &t_a,
            &t_b,
            &t_a_log,
            &t_dt_bias,
            &t_state,
            &t_z,
            &t_norm_w,
            &out,
            scale,
            hk,
            eps,
            GdnGate::Silu,
        )
        .expect("F32 fused decode");
        pass.commit_wait().expect("commit");

        let (rqkv, ra, rb, rz, rdt) = (
            cpu_ref::round_bf16(&qkv),
            cpu_ref::round_bf16(&a),
            cpu_ref::round_bf16(&b),
            cpu_ref::round_bf16(&z),
            cpu_ref::round_bf16(&dt_bias),
        );
        let (decay, beta) = cpu_ref::gdn_gates(&a_log, &ra, &rdt, &rb);
        let raw = cpu_ref::gdn_step(
            &rqkv[..hk * dim],
            &rqkv[hk * dim..2 * hk * dim],
            &rqkv[2 * hk * dim..],
            &mut ref_state,
            &decay,
            &beta,
            scale,
            h,
            hk,
            dim,
            dim,
        );
        let mut expected = vec![0.0f32; h * dim];
        for head in 0..h {
            let row = &raw[head * dim..(head + 1) * dim];
            let inv_rms = 1.0
                / (row.iter().map(|value| value * value).sum::<f32>() / dim as f32
                    + eps)
                    .sqrt();
            for d in 0..dim {
                let gate = rz[head * dim + d];
                expected[head * dim + d] =
                    norm_w[d] * row[d] * inv_rms * gate / (1.0 + (-gate).exp());
            }
        }
        cpu_ref::assert_close(&out.to_f32().expect("out"), &expected, 4e-2, 4e-2);
    }
    cpu_ref::assert_close(&t_state.to_f32().expect("state"), &ref_state, 2e-5, 2e-5);
}

/// Correctness matrix: the register scan vs the per-token cpu_ref from a
/// NONZERO initial state, over
/// M in {1, 7, 16, 33, 200, 2048} x vpk in {1, 2}, at the existing
/// tolerances. The full head geometry uses a shorter M list; small-head cells
/// cover the complete sequence-length matrix.
#[test]
fn gdn_prefill_regscan_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let dim = GDN_HEAD_DIM;
    let scale = 1.0 / (dim as f32).sqrt();
    let m_full: &[usize] = &[1, 7, 16, 33, 200, 2048];
    let m_shape: &[usize] = &[33, 200];
    for (seed, hk, h, ms) in [
        (41u64, 4usize, 4usize, m_full),
        (43, 2, 4, m_full),
        (45, 16, 16, m_shape),
        (47, 16, 32, m_shape),
    ] {
        for &m in ms {
            let mut rng = StdRng::seed_from_u64(seed + m as u64);
            let c = (2 * hk + h) * dim;

            let a_log = random_vec(&mut rng, h, -2.0, 0.5);
            let dt_bias = random_vec(&mut rng, h, -0.5, 0.5);
            let qkv = random_vec(&mut rng, m * c, -1.0, 1.0);
            let a = random_vec(&mut rng, m * h, -1.0, 1.0);
            let b = random_vec(&mut rng, m * h, -1.0, 1.0);
            let init_state = random_vec(&mut rng, h * dim * dim, -0.5, 0.5);

            let t_a_log = Tensor::from_f32(&ctx, &a_log, &[h]).expect("a_log");
            let t_dt_bias =
                Tensor::from_f32_as_bf16(&ctx, &dt_bias, &[h]).expect("dt_bias");
            let t_state =
                Tensor::from_f32(&ctx, &init_state, &[h, dim, dim]).expect("state");
            let (out_reg, state_reg) = run_regscan(
                &ctx,
                &qkv,
                &a,
                &b,
                &t_a_log,
                &t_dt_bias,
                &t_state,
                scale,
                hk,
                h,
                GDN_SCAN_KERNEL,
            );

            // Per-token cpu_ref reference over the same bf16-rounded
            // inputs.
            let (rqkv, ra, rb) = (
                cpu_ref::round_bf16(&qkv),
                cpu_ref::round_bf16(&a),
                cpu_ref::round_bf16(&b),
            );
            let rdt = cpu_ref::round_bf16(&dt_bias);
            let mut ref_state = init_state.clone();
            let mut expected = Vec::new();
            for t in 0..m {
                let row = &rqkv[t * c..(t + 1) * c];
                let (decay, beta) = cpu_ref::gdn_gates(
                    &a_log,
                    &ra[t * h..(t + 1) * h],
                    &rdt,
                    &rb[t * h..(t + 1) * h],
                );
                expected.extend(cpu_ref::gdn_step(
                    &row[..hk * dim],
                    &row[hk * dim..2 * hk * dim],
                    &row[2 * hk * dim..],
                    &mut ref_state,
                    &decay,
                    &beta,
                    scale,
                    h,
                    hk,
                    dim,
                    dim,
                ));
            }
            cpu_ref::assert_close(&out_reg, &expected, 2e-2, 2e-2);
            cpu_ref::assert_close(&state_reg, &ref_state, 5e-3, 5e-3);
        }
    }
}

/// The chunked scan against the per-token CPU reference and against the
/// serial scan, at the model's head shape and at small ones, with chunk
/// counts of one, several and a ragged last chunk, from a nonzero state.
/// It reads the state and the pseudo values through bf16 copies, so the
/// tolerance is looser than the serial scan's.
#[test]
fn gdn_prefill_chunked_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let dim = GDN_HEAD_DIM;
    let scale = 1.0 / (dim as f32).sqrt();
    for (seed, hk, h, ms) in [
        (61u64, 4usize, 4usize, &[64usize, 100, 200, 333][..]),
        (63, 2, 6, &[128, 250][..]),
        (65, 16, 48, &[200, 1024][..]),
    ] {
        for &m in ms {
            let mut rng = StdRng::seed_from_u64(seed + m as u64);
            let c = (2 * hk + h) * dim;
            let a_log = random_vec(&mut rng, h, -2.0, 0.5);
            let dt_bias = random_vec(&mut rng, h, -0.5, 0.5);
            let qkv = random_vec(&mut rng, m * c, -1.0, 1.0);
            let a = random_vec(&mut rng, m * h, -1.0, 1.0);
            let b = random_vec(&mut rng, m * h, -1.0, 1.0);
            let init_state = random_vec(&mut rng, h * dim * dim, -0.5, 0.5);

            let t_a_log = Tensor::from_f32(&ctx, &a_log, &[h]).expect("a_log");
            let t_dt_bias =
                Tensor::from_f32_as_bf16(&ctx, &dt_bias, &[h]).expect("dt_bias");
            // The inputs and the normalized rows sit in front of 64 rows of
            // NaN: a kernel reading past its rows shows in the results.
            let guarded = |data: &[f32], cols: usize| {
                let mut padded = data.to_vec();
                padded.extend(std::iter::repeat_n(f32::NAN, 64 * cols));
                Tensor::from_f32_as_bf16(&ctx, &padded, &[m + 64, cols])
                    .expect("padded")
                    .view(0, &[m, cols])
                    .expect("view")
            };
            let t_qkv = guarded(&qkv, c);
            let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, h]).expect("a");
            let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).expect("b");
            let st = staging_tensors(&ctx, m, hk, h);
            let qk_guard = guarded(&vec![0.0f32; m * 2 * hk * dim], 2 * hk * dim);
            let run = |name: Option<&str>| {
                let staging = GdnRegscanStaging { qk_norm: &qk_guard, ..st.staging() };
                let state =
                    Tensor::from_f32(&ctx, &init_state, &[h, dim, dim]).expect("state");
                let out = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).expect("out");
                let pass = ctx.begin().expect("pass");
                if let Some(name) = name {
                    gdn_prefill_scan_named(
                        &ctx, &pass, &t_qkv, &ta, &tb, &t_a_log, &t_dt_bias, &staging,
                        &state, &out, scale, hk, None, name,
                    )
                } else {
                    gdn_prefill(
                        &ctx, &pass, &t_qkv, &ta, &tb, &t_a_log, &t_dt_bias, &staging,
                        &state, &out, scale, hk,
                    )
                }
                .expect("scan");
                pass.commit_wait().expect("commit");
                (out.to_f32().expect("out"), state.to_f32().expect("state"))
            };
            // Without the 16x16 register layout, automatic routing must
            // stay serial even with chunk staging and long guarded inputs.
            let (out_reg, state_reg) = run(Some(GDN_SCAN_KERNEL));
            let (out_chunk, state_chunk) =
                run(ctx.matrix_units().then_some(GDN_CHUNK_SCAN));
            if !ctx.matrix_units() {
                assert_eq!(out_chunk, out_reg, "serial fallback output");
                assert_eq!(state_chunk, state_reg, "serial fallback state");
            }

            let (rqkv, ra, rb) = (
                cpu_ref::round_bf16(&qkv),
                cpu_ref::round_bf16(&a),
                cpu_ref::round_bf16(&b),
            );
            let rdt = cpu_ref::round_bf16(&dt_bias);
            let mut ref_state = init_state.clone();
            let mut expected = Vec::new();
            for t in 0..m {
                let row = &rqkv[t * c..(t + 1) * c];
                let (decay, beta) = cpu_ref::gdn_gates(
                    &a_log,
                    &ra[t * h..(t + 1) * h],
                    &rdt,
                    &rb[t * h..(t + 1) * h],
                );
                expected.extend(cpu_ref::gdn_step(
                    &row[..hk * dim],
                    &row[hk * dim..2 * hk * dim],
                    &row[2 * hk * dim..],
                    &mut ref_state,
                    &decay,
                    &beta,
                    scale,
                    h,
                    hk,
                    dim,
                    dim,
                ));
            }
            let max_err = |x: &[f32], y: &[f32]| {
                x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
            };
            let scale_of = |x: &[f32]| x.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            eprintln!(
                "hk {hk} h {h} m {m}: out |chunk - cpu| {:.4}, |serial - cpu| {:.4} (scale {:.2}); state |chunk - cpu| {:.5}, |serial - cpu| {:.5} (scale {:.2})",
                max_err(&out_chunk, &expected),
                max_err(&out_reg, &expected),
                scale_of(&expected),
                max_err(&state_chunk, &ref_state),
                max_err(&state_reg, &ref_state),
                scale_of(&ref_state),
            );
            assert!(out_chunk.iter().all(|x| x.is_finite()), "non-finite output");
            cpu_ref::assert_close(&out_chunk, &expected, 5e-2, 5e-2);
            cpu_ref::assert_close(&state_chunk, &ref_state, 2e-2, 2e-2);
        }
    }
}

/// Verifies both V2 C=64 4-block masked Neumann variants (`gdn_chunk_nm` and
/// reordered-WS `gdn_chunk_tw`) against the per-token CPU reference across
/// chunk-boundary lengths (1, 15, 16, 32, 64, 65, 128, 1024) and GVA ratios
/// (1, 2, 3, 4), including extreme decay/beta regimes and collinear keys.
#[cfg(target_os = "linux")]
#[test]
fn gdn_prefill_v2_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix_units() {
        return;
    }
    let dim = GDN_HEAD_DIM;
    let scale = 1.0 / (dim as f32).sqrt();
    let variants = [GDN_CHUNK_NM, GDN_CHUNK_TW];

    // Chunk lengths and GVA ratios (vpk = 1, 2, 3, 4).
    for (seed, hk, h, ms) in [
        (101u64, 4usize, 4usize, &[1usize, 15, 16, 32, 64, 65, 128][..]),
        (103, 2, 4, &[64, 65, 128][..]),
        (105, 2, 6, &[64, 128][..]),
        (107, 2, 8, &[64, 128][..]),
        (109, 16, 48, &[128, 1024][..]),
    ] {
        for &m in ms {
            let mut rng = StdRng::seed_from_u64(seed + m as u64);
            let c = (2 * hk + h) * dim;
            let a_log = random_vec(&mut rng, h, -2.0, 0.5);
            let dt_bias = random_vec(&mut rng, h, -0.5, 0.5);
            let qkv = random_vec(&mut rng, m * c, -1.0, 1.0);
            let a = random_vec(&mut rng, m * h, -1.0, 1.0);
            let b = random_vec(&mut rng, m * h, -1.0, 1.0);
            let init_state = random_vec(&mut rng, h * dim * dim, -0.5, 0.5);

            let t_a_log = Tensor::from_f32(&ctx, &a_log, &[h]).expect("a_log");
            let t_dt_bias =
                Tensor::from_f32_as_bf16(&ctx, &dt_bias, &[h]).expect("dt_bias");
            let t_qkv = Tensor::from_f32_as_bf16(&ctx, &qkv, &[m, c]).expect("qkv");
            let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, h]).expect("a");
            let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).expect("b");
            let st = staging_tensors(&ctx, m, hk, h);

            let (rqkv, ra, rb) = (
                cpu_ref::round_bf16(&qkv),
                cpu_ref::round_bf16(&a),
                cpu_ref::round_bf16(&b),
            );
            let rdt = cpu_ref::round_bf16(&dt_bias);
            let mut ref_state = init_state.clone();
            let mut expected = Vec::new();
            for t in 0..m {
                let row = &rqkv[t * c..(t + 1) * c];
                let (decay, beta) = cpu_ref::gdn_gates(
                    &a_log,
                    &ra[t * h..(t + 1) * h],
                    &rdt,
                    &rb[t * h..(t + 1) * h],
                );
                expected.extend(cpu_ref::gdn_step(
                    &row[..hk * dim],
                    &row[hk * dim..2 * hk * dim],
                    &row[2 * hk * dim..],
                    &mut ref_state,
                    &decay,
                    &beta,
                    scale,
                    h,
                    hk,
                    dim,
                    dim,
                ));
            }

            for variant in variants {
                let staging = st.staging();
                let state =
                    Tensor::from_f32(&ctx, &init_state, &[h, dim, dim]).expect("state");
                let out = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).expect("out");
                let pass = ctx.begin().expect("pass");
                gdn_prefill_scan_named(
                    &ctx, &pass, &t_qkv, &ta, &tb, &t_a_log, &t_dt_bias, &staging,
                    &state, &out, scale, hk, None, variant,
                )
                .expect("v2 scan");
                pass.commit_wait().expect("commit");
                let got_out = out.to_f32().expect("out");
                let got_state = state.to_f32().expect("state");
                assert!(
                    got_out.iter().all(|x| x.is_finite()),
                    "{variant} non-finite out hk={hk} h={h} m={m}"
                );
                assert!(
                    got_state.iter().all(|x| x.is_finite()),
                    "{variant} non-finite state hk={hk} h={h} m={m}"
                );
                cpu_ref::assert_close(&got_out, &expected, 5e-2, 5e-2);
                cpu_ref::assert_close(&got_state, &ref_state, 2e-2, 2e-2);
            }
        }
    }

    // Extreme decay/beta regimes and collinear keys (stress tests the 4-block
    // masked Neumann inverse and causal decay scaling).
    let (hk, h, m) = (2usize, 4usize, 64usize);
    let c = (2 * hk + h) * dim;
    for (label, a_log_v, dt_v, a_range, b_range, collinear) in [
        ("near_zero_g", -8.0f32, -8.0f32, (-4.0, -2.0), (-0.5, 4.0), false),
        ("strong_decay", 2.0, 4.0, (2.0, 8.0), (-2.0, 6.0), false),
        ("beta_extreme", -1.0, 0.0, (-1.0, 1.0), (-10.0, 10.0), false),
        ("collinear_g0_b1", -10.0, -10.0, (-4.5, -3.5), (7.5, 8.5), true),
    ] {
        let mut rng = StdRng::seed_from_u64(211 + label.len() as u64);
        let a_log = vec![a_log_v; h];
        let dt_bias = vec![dt_v; h];
        let mut qkv = random_vec(&mut rng, m * c, -1.0, 1.0);
        if collinear {
            let base_k = random_vec(&mut rng, hk * dim, -1.0, 1.0);
            for t in 0..m {
                for d in 0..hk * dim {
                    qkv[t * c + hk * dim + d] =
                        base_k[d] + rng.gen_range(-0.02f32..0.02f32);
                }
            }
        }
        let a = random_vec(&mut rng, m * h, a_range.0, a_range.1);
        let b = random_vec(&mut rng, m * h, b_range.0, b_range.1);
        let init_state = random_vec(&mut rng, h * dim * dim, -0.25, 0.25);

        let t_a_log = Tensor::from_f32(&ctx, &a_log, &[h]).expect("a_log");
        let t_dt_bias =
            Tensor::from_f32_as_bf16(&ctx, &dt_bias, &[h]).expect("dt_bias");
        let t_qkv = Tensor::from_f32_as_bf16(&ctx, &qkv, &[m, c]).expect("qkv");
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, h]).expect("a");
        let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).expect("b");
        let st = staging_tensors(&ctx, m, hk, h);

        let (rqkv, ra, rb) = (
            cpu_ref::round_bf16(&qkv),
            cpu_ref::round_bf16(&a),
            cpu_ref::round_bf16(&b),
        );
        let rdt = cpu_ref::round_bf16(&dt_bias);
        let mut ref_state = init_state.clone();
        let mut expected = Vec::new();
        for t in 0..m {
            let row = &rqkv[t * c..(t + 1) * c];
            let (decay, beta) = cpu_ref::gdn_gates(
                &a_log,
                &ra[t * h..(t + 1) * h],
                &rdt,
                &rb[t * h..(t + 1) * h],
            );
            expected.extend(cpu_ref::gdn_step(
                &row[..hk * dim],
                &row[hk * dim..2 * hk * dim],
                &row[2 * hk * dim..],
                &mut ref_state,
                &decay,
                &beta,
                scale,
                h,
                hk,
                dim,
                dim,
            ));
        }

        for variant in variants {
            let staging = st.staging();
            let state =
                Tensor::from_f32(&ctx, &init_state, &[h, dim, dim]).expect("state");
            let out = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).expect("out");
            let pass = ctx.begin().expect("pass");
            gdn_prefill_scan_named(
                &ctx, &pass, &t_qkv, &ta, &tb, &t_a_log, &t_dt_bias, &staging, &state,
                &out, scale, hk, None, variant,
            )
            .expect("v2 extreme");
            pass.commit_wait().expect("commit");
            let got_out = out.to_f32().expect("out");
            let got_state = state.to_f32().expect("state");
            assert!(
                got_out.iter().all(|x| x.is_finite()),
                "{variant} {label} non-finite out"
            );
            assert!(
                got_state.iter().all(|x| x.is_finite()),
                "{variant} {label} non-finite state"
            );
            let tol = if collinear { 8e-2 } else { 5e-2 };
            cpu_ref::assert_close(&got_out, &expected, tol, tol);
            cpu_ref::assert_close(&got_state, &ref_state, tol, tol);
        }
    }
}

/// Chunk-boundary state carry through the regscan kernel: splitting a
/// sequence into chunks only round-trips the fp32 state through device
/// memory (which the kernel does at entry/exit anyway), so outputs and
/// the final state must be BIT-identical to the single-shot run.
#[test]
fn gdn_prefill_regscan_chunk_carry_bit_identical() {
    let ctx = MetalContext::new().expect("metal context");
    let dim = GDN_HEAD_DIM;
    let scale = 1.0 / (dim as f32).sqrt();
    let (m, chunk) = (200usize, 64usize);

    for (seed, hk, h) in [(51u64, 4usize, 4usize), (53, 2, 4)] {
        let mut rng = StdRng::seed_from_u64(seed);
        let c = (2 * hk + h) * dim;

        let a_log = random_vec(&mut rng, h, -2.0, 0.5);
        let dt_bias = random_vec(&mut rng, h, -0.5, 0.5);
        let qkv = random_vec(&mut rng, m * c, -1.0, 1.0);
        let a = random_vec(&mut rng, m * h, -1.0, 1.0);
        let b = random_vec(&mut rng, m * h, -1.0, 1.0);
        let init_state = random_vec(&mut rng, h * dim * dim, -0.5, 0.5);

        let t_a_log = Tensor::from_f32(&ctx, &a_log, &[h]).expect("a_log");
        let t_dt_bias =
            Tensor::from_f32_as_bf16(&ctx, &dt_bias, &[h]).expect("dt_bias");

        let state_full =
            Tensor::from_f32(&ctx, &init_state, &[h, dim, dim]).expect("state");
        let (out_full, final_full) = run_regscan(
            &ctx,
            &qkv,
            &a,
            &b,
            &t_a_log,
            &t_dt_bias,
            &state_full,
            scale,
            hk,
            h,
            GDN_SCAN_KERNEL,
        );

        let state_chunked =
            Tensor::from_f32(&ctx, &init_state, &[h, dim, dim]).expect("state");
        let mut out_chunked = Vec::new();
        let mut final_chunked = Vec::new();
        for t0 in (0..m).step_by(chunk) {
            let t1 = (t0 + chunk).min(m);
            let (out, state) = run_regscan(
                &ctx,
                &qkv[t0 * c..t1 * c],
                &a[t0 * h..t1 * h],
                &b[t0 * h..t1 * h],
                &t_a_log,
                &t_dt_bias,
                &state_chunked,
                scale,
                hk,
                h,
                GDN_SCAN_KERNEL,
            );
            out_chunked.extend(out);
            final_chunked = state;
        }
        assert_eq!(out_full, out_chunked, "chunked outputs diverged");
        assert_eq!(final_full, final_chunked, "chunked final state diverged");
    }
}

/// Chunk sequences covering single tokens, tile boundaries, a full
/// prefill chunk, and window carry across chunks including trailing
/// chunks shorter than the window (M < KD-1).
fn conv1d_chunk_cases() -> Vec<Vec<usize>> {
    let tile = CONV1D_PREFILL_TILE;
    vec![
        vec![1],
        vec![3],
        vec![4],
        vec![16],
        vec![tile - 1],
        vec![tile],
        vec![tile + 1],
        vec![2048],
        vec![tile + 1, 2],
        vec![2, 2],
        vec![5, tile],
    ]
}

#[test]
fn conv1d_prefill_matches_looped_step() {
    let ctx = MetalContext::new().expect("metal context");

    for kd in [4usize, 9] {
        for chunks in conv1d_chunk_cases() {
            let mut rng = StdRng::seed_from_u64(14 + kd as u64);
            let c = 96;
            let w = random_vec(&mut rng, kd * c, -1.0, 1.0);
            let win0 = random_vec(&mut rng, c * (kd - 1), -1.0, 1.0);
            // The inactive buffer starts as garbage: the final tile must
            // overwrite every slot of it.
            let junk = random_vec(&mut rng, c * (kd - 1), -9.0, 9.0);
            let tw = Tensor::from_f32_as_bf16(&ctx, &w, &[kd, c]).expect("w");
            let windows = [
                Tensor::from_f32_as_bf16(&ctx, &win0, &[c, kd - 1]).expect("window a"),
                Tensor::from_f32_as_bf16(&ctx, &junk, &[c, kd - 1]).expect("window b"),
            ];
            let mut slot = 0;
            let rw = cpu_ref::round_bf16(&w);
            let mut ref_window = cpu_ref::round_bf16(&win0);

            for m in chunks {
                let x = random_vec(&mut rng, m * c, -1.0, 1.0);
                let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[m, c]).expect("x");
                let out = Tensor::zeros(&ctx, &[m, c], DType::BF16).expect("out");

                let pass = ctx.begin().expect("pass");
                conv1d_prefill(
                    &ctx,
                    &pass,
                    &windows[slot],
                    &windows[1 - slot],
                    &tx,
                    &tw,
                    &out,
                )
                .expect("conv1d_prefill");
                pass.commit_wait().expect("commit");
                slot = 1 - slot;

                let rx = cpu_ref::round_bf16(&x);
                let mut expected = Vec::new();
                for t in 0..m {
                    expected.extend(cpu_ref::conv1d_step(
                        &mut ref_window,
                        &rx[t * c..(t + 1) * c],
                        &rw,
                        c,
                        kd,
                    ));
                }
                cpu_ref::assert_close(
                    &out.to_f32().expect("read"),
                    &expected,
                    2e-2,
                    2e-2,
                );
                cpu_ref::assert_close(
                    &windows[slot].to_f32().expect("window"),
                    &ref_window,
                    2e-2,
                    2e-2,
                );
            }
        }
    }
}

/// Serial prefill conv oracle; tiled output and carried window must match bits.
const CONV1D_SERIAL_REF: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void conv1d_prefill_serial_ref(device bfloat*       window [[buffer(0)]],
                                      device const bfloat* x      [[buffer(1)]],
                                      device const bfloat* w      [[buffer(2)]],
                                      device bfloat*       out    [[buffer(3)]],
                                      constant uint&       C      [[buffer(4)]],
                                      constant uint&       KD     [[buffer(5)]],
                                      constant uint&       M      [[buffer(6)]],
                                      uint c [[thread_position_in_grid]]) {
    uint taps = KD - 1;
    float win[8];
    for (uint t = 0; t < taps; ++t) {
        win[t] = float(window[c * taps + t]);
    }
    for (uint m = 0; m < M; ++m) {
        float acc = 0.0f;
        for (uint t = 0; t < taps; ++t) {
            acc += win[t] * float(w[t * C + c]);
        }
        float xc = float(x[(ulong)m * C + c]);
        acc += xc * float(w[taps * C + c]);
        out[(ulong)m * C + c] = bfloat(acc / (1.0f + exp(-acc)));
        for (uint t = 0; t + 1 < taps; ++t) {
            win[t] = win[t + 1];
        }
        win[taps - 1] = xc;
    }
    for (uint t = 0; t < taps; ++t) {
        window[c * taps + t] = bfloat(win[t]);
    }
}
"#;

#[test]
fn conv1d_prefill_bitwise_matches_serial_reference() {
    let ctx = MetalContext::new().expect("metal context");
    let tile = CONV1D_PREFILL_TILE;
    let ref_pipeline = ctx
        .pipeline("conv1d_prefill_serial_ref", CONV1D_SERIAL_REF, MslVersion::V3_1)
        .expect("ref pipeline");

    for (seed, c, kd, chunks) in [
        (31u64, 96usize, 4usize, vec![2048]),
        (32, 96, 4, vec![tile + 1, 2]),
        (33, 300, 4, vec![tile, 1, 3]),
        (34, 96, 2, vec![tile - 1, 16]),
        (35, 96, 9, vec![2, tile + 1, 4]),
    ] {
        let mut rng = StdRng::seed_from_u64(seed);
        let w = random_vec(&mut rng, kd * c, -1.0, 1.0);
        let win0 = random_vec(&mut rng, c * (kd - 1), -1.0, 1.0);
        let junk = random_vec(&mut rng, c * (kd - 1), -9.0, 9.0);
        let tw = Tensor::from_f32_as_bf16(&ctx, &w, &[kd, c]).expect("w");
        let win_new = [
            Tensor::from_f32_as_bf16(&ctx, &win0, &[c, kd - 1]).expect("win a"),
            Tensor::from_f32_as_bf16(&ctx, &junk, &[c, kd - 1]).expect("win b"),
        ];
        let mut slot = 0;
        let win_ref =
            Tensor::from_f32_as_bf16(&ctx, &win0, &[c, kd - 1]).expect("win ref");

        for m in chunks {
            let x = random_vec(&mut rng, m * c, -1.0, 1.0);
            let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[m, c]).expect("x");
            let out_new = Tensor::zeros(&ctx, &[m, c], DType::BF16).expect("out");
            let out_ref = Tensor::zeros(&ctx, &[m, c], DType::BF16).expect("ref");

            let pass = ctx.begin().expect("pass");
            conv1d_prefill(
                &ctx,
                &pass,
                &win_new[slot],
                &win_new[1 - slot],
                &tx,
                &tw,
                &out_new,
            )
            .expect("conv1d_prefill");
            pass.dispatch_at(
                &ref_pipeline,
                &[win_ref.binding(), tx.binding(), tw.binding(), out_ref.binding()],
                &[&u32_bytes(c), &u32_bytes(kd), &u32_bytes(m)],
                Grid::Threads { grid: (c, 1, 1), threadgroup: (256.min(c), 1, 1) },
            )
            .expect("serial ref dispatch");
            pass.commit_wait().expect("commit");
            slot = 1 - slot;

            assert_eq!(
                out_new.to_f32().expect("read out"),
                out_ref.to_f32().expect("read ref out"),
                "output diverged from the serial kernel (c={c} kd={kd} m={m})"
            );
            // The freshly written (now active) slot must carry exactly
            // the serial kernel's in-place window.
            assert_eq!(
                win_new[slot].to_f32().expect("read window"),
                win_ref.to_f32().expect("read ref window"),
                "window diverged from the serial kernel (c={c} kd={kd} m={m})"
            );
        }
    }
}

#[test]
fn conv1d_step_matches_cpu_over_steps() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(11);
    let (c, kd) = (96, 4);

    let w = random_vec(&mut rng, kd * c, -1.0, 1.0);
    let tw = Tensor::from_f32_as_bf16(&ctx, &w, &[kd, c]).expect("w");
    let t_window = Tensor::zeros(&ctx, &[c, kd - 1], DType::BF16).expect("window");
    let mut ref_window = vec![0.0f32; c * (kd - 1)];

    for _ in 0..8 {
        let x = random_vec(&mut rng, c, -1.0, 1.0);
        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[c]).expect("x");
        let out = Tensor::zeros(&ctx, &[c], DType::BF16).expect("out");

        let pass = ctx.begin().expect("pass");
        conv1d_step(&ctx, &pass, &t_window, &tx, &tw, &out).expect("conv1d_step");
        pass.commit_wait().expect("commit");

        let expected = cpu_ref::conv1d_step(
            &mut ref_window,
            &cpu_ref::round_bf16(&x),
            &cpu_ref::round_bf16(&w),
            c,
            kd,
        );
        cpu_ref::assert_close(&out.to_f32().expect("read"), &expected, 2e-2, 2e-2);
    }
}

#[test]
fn gated_rmsnorm_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(12);
    // Cover both the zero-barrier D == 128 route and the general route (D == 256).
    for (rows, d) in [(16, 128), (5, 128), (7, 256)] {
        let eps = 1e-6;

        let x = random_vec(&mut rng, rows * d, -2.0, 2.0);
        let gate = random_vec(&mut rng, rows * d, -2.0, 2.0);
        let w = random_vec(&mut rng, d, 0.5, 1.5);

        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[rows, d]).expect("x");
        let tg = Tensor::from_f32_as_bf16(&ctx, &gate, &[rows, d]).expect("gate");
        let tw = Tensor::from_f32(&ctx, &w, &[d]).expect("w");
        let out = Tensor::zeros(&ctx, &[rows, d], DType::BF16).expect("out");

        let pass = ctx.begin().expect("pass");
        gated_rmsnorm(&ctx, &pass, &tx, &tg, &tw, &out, eps, GdnGate::Silu)
            .expect("gated_rmsnorm");
        pass.commit_wait().expect("commit");

        let expected = cpu_ref::gated_rmsnorm(
            &cpu_ref::round_bf16(&x),
            &cpu_ref::round_bf16(&gate),
            &w,
            d,
            eps,
        );
        cpu_ref::assert_close(&out.to_f32().expect("read"), &expected, 2e-2, 2e-2);
    }
}

#[test]
fn gated_rmsnorm_sigmoid_gate_matches_cpu() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(77);
    // Cover both small rows (< 8, workgroup path) and ragged rows >= 8 (subgroup path).
    for rows in [6usize, 19usize] {
        let d = 128usize;
        let eps = 1e-6;
        let x = random_vec(&mut rng, rows * d, -2.0, 2.0);
        let gate = random_vec(&mut rng, rows * d, -3.0, 3.0);
        let w = random_vec(&mut rng, d, 0.5, 1.5);
        let tx = Tensor::from_f32_as_bf16(&ctx, &x, &[rows, d]).expect("x");
        let tg = Tensor::from_f32_as_bf16(&ctx, &gate, &[rows, d]).expect("gate");
        let tw = Tensor::from_f32(&ctx, &w, &[d]).expect("w");
        let out = Tensor::zeros(&ctx, &[rows, d], DType::BF16).expect("out");
        let pass = ctx.begin().expect("pass");
        gated_rmsnorm(&ctx, &pass, &tx, &tg, &tw, &out, eps, GdnGate::Sigmoid)
            .expect("gated");
        pass.commit_wait().expect("commit");
        let expected = cpu_ref::gated_rmsnorm_with(
            &cpu_ref::round_bf16(&x),
            &cpu_ref::round_bf16(&gate),
            &w,
            d,
            eps,
            cpu_ref::sigmoid,
        );
        cpu_ref::assert_close(&out.to_f32().expect("read"), &expected, 2e-2, 2e-2);
    }
}

/// The intermediate states the regscan records after each token are exactly
/// the states a scan over that many tokens would leave behind (the register
/// values are the same; only the store differs), so rolling back to one of
/// them is bit-identical to never having fed the rejected tokens.
#[test]
fn gdn_prefill_regscan_mid_states_match_prefix_scans() {
    let ctx = MetalContext::new().expect("metal context");
    let dim = GDN_HEAD_DIM;
    let (hk, h, m) = (2usize, 4usize, 4usize);
    let scale = 1.0 / (dim as f32).sqrt();
    let mut rng = StdRng::seed_from_u64(91);
    let c = (2 * hk + h) * dim;
    let a_log = Tensor::from_f32(&ctx, &random_vec(&mut rng, h, -2.0, 0.5), &[h])
        .expect("a_log");
    let dt_bias =
        Tensor::from_f32_as_bf16(&ctx, &random_vec(&mut rng, h, -0.5, 0.5), &[h])
            .expect("dt_bias");
    let qkv = random_vec(&mut rng, m * c, -1.0, 1.0);
    let a = random_vec(&mut rng, m * h, -1.0, 1.0);
    let b = random_vec(&mut rng, m * h, -1.0, 1.0);
    let init_state = random_vec(&mut rng, h * dim * dim, -0.5, 0.5);

    // Full scan with mid capture of the first m-1 tokens.
    let state = Tensor::from_f32(&ctx, &init_state, &[h, dim, dim]).expect("state");
    let mid = Tensor::zeros(&ctx, &[m - 1, h, dim, dim], DType::F32).expect("mid");
    let t_qkv = Tensor::from_f32_as_bf16(&ctx, &qkv, &[m, c]).expect("qkv");
    let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, h]).expect("a");
    let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).expect("b");
    let st = staging_tensors(&ctx, m, hk, h);
    let staging = st.staging();
    let out = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).expect("out");
    let pass = ctx.begin().expect("pass");
    gdn_prefill_mid(
        &ctx,
        &pass,
        &t_qkv,
        &ta,
        &tb,
        &a_log,
        &dt_bias,
        &staging,
        &state,
        &out,
        scale,
        hk,
        Some(&mid),
    )
    .expect("gdn_prefill_mid");
    pass.commit_wait().expect("commit");
    let mid_all = mid.to_f32().expect("read mid");
    let per = h * dim * dim;

    for n in 1..m {
        let prefix_state =
            Tensor::from_f32(&ctx, &init_state, &[h, dim, dim]).expect("state");
        let (_, got) = run_regscan(
            &ctx,
            &qkv[..n * c],
            &a[..n * h],
            &b[..n * h],
            &a_log,
            &dt_bias,
            &prefix_state,
            scale,
            hk,
            h,
            serial_scan(&ctx, n),
        );
        assert_eq!(got, mid_all[(n - 1) * per..n * per], "mid state after {n} tokens");
    }
    // A caller that passes more mid slots than tokens is rejected.
    let too_many = Tensor::zeros(&ctx, &[m + 1, h, dim, dim], DType::F32).expect("mid");
    let pass = ctx.begin().expect("pass");
    assert!(
        gdn_prefill_mid(
            &ctx,
            &pass,
            &t_qkv,
            &ta,
            &tb,
            &a_log,
            &dt_bias,
            &staging,
            &state,
            &out,
            scale,
            hk,
            Some(&too_many)
        )
        .is_err()
    );
}

/// Rolling a conv window back to `n` rows equals running the conv over just
/// those rows, for GDN (S = KD-1) and PLE-like (S = 9) window lengths.
#[test]
fn conv_window_rollback_matches_prefix_window() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(93);
    for s in [3usize, 9] {
        let (c, m) = (40usize, 5usize);
        let kd = s + 1; // a plain conv with KD-1 = s taps keeps an S-long window (GPU cross-check only for KD <= 9)
        let win0 = random_vec(&mut rng, c * s, -1.0, 1.0);
        let x = random_vec(&mut rng, m * c, -1.0, 1.0);
        let w = random_vec(&mut rng, kd * c, -1.0, 1.0);
        let t_win0 = Tensor::from_f32_as_bf16(&ctx, &win0, &[c, s]).expect("win0");
        let t_x = Tensor::from_f32_as_bf16(&ctx, &x, &[m, c]).expect("x");
        let t_w = Tensor::from_f32_as_bf16(&ctx, &w, &[kd, c]).expect("w");
        let (r_win0, r_x) =
            (t_win0.to_f32().expect("read"), t_x.to_f32().expect("read"));
        for n in 0..=m {
            // Host reference: the last S entries of win0 ++ x[..n] per channel.
            let host: Vec<f32> = (0..c)
                .flat_map(|ch| {
                    let seq: Vec<f32> = (0..s)
                        .map(|i| r_win0[ch * s + i])
                        .chain((0..n).map(|r| r_x[r * c + ch]))
                        .collect();
                    seq[seq.len() - s..].to_vec()
                })
                .collect();
            let expected = if n == 0 || kd > 9 {
                host
            } else {
                let win_out =
                    Tensor::zeros(&ctx, &[c, s], DType::BF16).expect("win_out");
                let out = Tensor::zeros(&ctx, &[n, c], DType::BF16).expect("out");
                let xn = t_x.view(0, &[n, c]).expect("prefix");
                let pass = ctx.begin().expect("pass");
                conv1d_prefill(&ctx, &pass, &t_win0, &win_out, &xn, &t_w, &out)
                    .expect("conv1d_prefill");
                pass.commit_wait().expect("commit");
                let gpu = win_out.to_f32().expect("read");
                assert_eq!(
                    gpu, host,
                    "host window reference vs conv1d_prefill, S={s} n={n}"
                );
                gpu
            };
            let rolled = Tensor::zeros(&ctx, &[c, s], DType::BF16).expect("rolled");
            let pass = ctx.begin().expect("pass");
            conv_window_rollback(&ctx, &pass, &t_win0, &t_x, &rolled, n)
                .expect("rollback");
            pass.commit_wait().expect("commit");
            assert_eq!(rolled.to_f32().expect("read"), expected, "S={s} n={n}");

            // When skip_n == m, n == m leaves a pre-populated window untouched,
            // while n < m rewinds it to the prefix window.
            let sentinel = vec![42.0f32; c * s];
            let skipped =
                Tensor::from_f32_as_bf16(&ctx, &sentinel, &[c, s]).expect("skip");
            let pass = ctx.begin().expect("pass");
            conv_window_rollback_if_lt(&ctx, &pass, &t_win0, &t_x, &skipped, n, m)
                .expect("rollback_if_lt");
            pass.commit_wait().expect("commit");
            if n >= m {
                assert_eq!(
                    skipped.to_f32().expect("read"),
                    sentinel,
                    "S={s} n={n} skip"
                );
            } else {
                assert_eq!(
                    skipped.to_f32().expect("read"),
                    expected,
                    "S={s} n={n} rewind"
                );
            }
        }
    }
}

/// GPU time of the two recurrence kernels at Qwen3.8-Flash-Next's shape over
/// 36 layers, for small token counts: the register scan (prefill) against
/// the coalesced single-token step kernel looped per token.
#[test]
#[ignore = "timing; run with --nocapture"]
fn gdn_small_m_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let dim = GDN_HEAD_DIM;
    let (hk, h, layers) = (16usize, 48usize, 36usize);
    let scale = 1.0 / (dim as f32).sqrt();
    let mut rng = StdRng::seed_from_u64(5);
    let c = (2 * hk + h) * dim;
    let a_log = Tensor::from_f32(&ctx, &random_vec(&mut rng, h, -2.0, 0.5), &[h])
        .expect("a_log");
    let dt_bias =
        Tensor::from_f32_as_bf16(&ctx, &random_vec(&mut rng, h, -0.5, 0.5), &[h])
            .expect("dt_bias");
    let norm_w = Tensor::from_f32(&ctx, &vec![1.0; dim], &[dim]).expect("norm_w");
    let states: Vec<Tensor> = (0..layers)
        .map(|_| {
            Tensor::from_f32(
                &ctx,
                &random_vec(&mut rng, h * dim * dim, -0.5, 0.5),
                &[h, dim, dim],
            )
            .expect("state")
        })
        .collect();
    for m in [1usize, 2, 4] {
        let qkv = Tensor::from_f32_as_bf16(
            &ctx,
            &random_vec(&mut rng, m * c, -1.0, 1.0),
            &[m, c],
        )
        .expect("qkv");
        let a = Tensor::from_f32_as_bf16(
            &ctx,
            &random_vec(&mut rng, m * h, -1.0, 1.0),
            &[m, h],
        )
        .expect("a");
        let b = Tensor::from_f32_as_bf16(
            &ctx,
            &random_vec(&mut rng, m * h, -1.0, 1.0),
            &[m, h],
        )
        .expect("b");
        let z = Tensor::from_f32_as_bf16(
            &ctx,
            &random_vec(&mut rng, m * h * dim, -1.0, 1.0),
            &[m, h * dim],
        )
        .expect("z");
        let st = staging_tensors(&ctx, m, hk, h);
        let staging = st.staging();
        let out = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).expect("out");
        let gated = Tensor::zeros(&ctx, &[h * dim], DType::BF16).expect("gated");
        for variant in ["regscan", "step-loop"] {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let pass = ctx.begin_concurrent().expect("pass");
                for state in &states {
                    if variant == "regscan" {
                        gdn_prefill(
                            &ctx, &pass, &qkv, &a, &b, &a_log, &dt_bias, &staging,
                            state, &out, scale, hk,
                        )
                        .expect("regscan");
                    } else {
                        for t in 0..m {
                            let row = |x: &Tensor, w: usize| {
                                x.view(t * w, &[w]).expect("row")
                            };
                            gdn_step_gated_fused(
                                &ctx,
                                &pass,
                                &row(&qkv, c),
                                &row(&a, h),
                                &row(&b, h),
                                &a_log,
                                &dt_bias,
                                state,
                                &row(&z, h * dim),
                                &norm_w,
                                &gated,
                                scale,
                                hk,
                                1e-6,
                                GdnGate::Sigmoid,
                            )
                            .expect("step");
                            pass.level_barrier(&[state]).expect("barrier");
                        }
                    }
                    pass.level_barrier(&[state]).expect("barrier");
                }
                let done = pass.commit().expect("commit").wait_retain().expect("wait");
                let t = done.timing().expect("timing");
                best = best.min(t.gpu_end_secs - t.gpu_start_secs);
            }
            eprintln!("gdn {layers} layers m={m} {variant}: {:.2} ms", best * 1e3);
        }
    }
}

/// Per-dispatch GPU time of the prefill scan at the model's chunk shape
/// (4096 tokens, 48 value heads over 16 key heads) on the profile
/// transport, for the kernels `LILY_GDN_SCAN_KERNELS` names (comma
/// separated, rotated per round so they share the GPU's conditions; the
/// shipped scan and the single-column one by default): minimum and median
/// over the dispatches.
#[test]
#[ignore = "timing only"]
fn gdn_prefill_scan_timing() {
    let ctx = MetalContext::new_with_profile(true).expect("metal context");
    let mut rng = StdRng::seed_from_u64(61);
    let (dim, hk, h) = (GDN_HEAD_DIM, 16usize, 48usize);
    let scale = 1.0 / (dim as f32).sqrt();
    let c = (2 * hk + h) * dim;
    let ms_list: Vec<usize> = std::env::var("LILY_GDN_SCAN_MS")
        .map(|v| v.split(',').map(|s| s.parse().expect("M")).collect())
        .unwrap_or_else(|_| vec![1024, 4096, 8192, 16384]);
    let names: Vec<String> = std::env::var("LILY_GDN_SCAN_KERNELS")
        .map(|v| v.split(',').map(str::to_string).collect())
        .unwrap_or_else(|_| {
            vec![
                GDN_CHUNK_2PASS.to_string(),
                GDN_CHUNK_NM.to_string(),
                GDN_CHUNK_TW.to_string(),
            ]
        });
    let rounds = 6;
    let warmup = std::env::var("LILY_GDN_SCAN_WARMUP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6usize);
    let a_log = random_vec(&mut rng, h, -2.0, 0.5);
    let dt_bias = random_vec(&mut rng, h, -0.5, 0.5);
    let t_a_log = Tensor::from_f32(&ctx, &a_log, &[h]).expect("a_log");
    let t_dt_bias = Tensor::from_f32_as_bf16(&ctx, &dt_bias, &[h]).expect("dt_bias");
    let state = Tensor::zeros(&ctx, &[h, dim, dim], DType::F32).expect("state");

    for &m in &ms_list {
        let qkv = random_vec(&mut rng, m * c, -1.0, 1.0);
        let a = random_vec(&mut rng, m * h, -1.0, 1.0);
        let b = random_vec(&mut rng, m * h, -1.0, 1.0);
        let t_qkv = Tensor::from_f32_as_bf16(&ctx, &qkv, &[m, c]).expect("qkv");
        let ta = Tensor::from_f32_as_bf16(&ctx, &a, &[m, h]).expect("a");
        let tb = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).expect("b");
        let st = staging_tensors(&ctx, m, hk, h);
        let staging = st.staging();
        let out = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).expect("out");
        eprintln!("=== M={m} HK={hk} H={h} D={dim} ===");
        let mut by_name: Vec<Vec<f64>> = vec![Vec::new(); names.len()];
        let mut by_wy: Vec<Vec<f64>> = vec![Vec::new(); names.len()];
        let mut by_scan: Vec<Vec<f64>> = vec![Vec::new(); names.len()];
        for round in 0..warmup + rounds {
            if round == warmup {
                crate::metal::profile::take();
            }
            for k in 0..names.len() {
                let idx = (k + round) % names.len();
                let name = &names[idx];
                let pass = ctx.begin().expect("pass");
                gdn_prefill_scan_named(
                    &ctx, &pass, &t_qkv, &ta, &tb, &t_a_log, &t_dt_bias, &staging,
                    &state, &out, scale, hk, None, name,
                )
                .expect("gdn_prefill");
                pass.commit_wait().expect("commit");
                if round >= warmup {
                    let passes = crate::metal::profile::take();
                    let wy_ms: f64 = passes
                        .iter()
                        .flat_map(|p| p.kernels.iter())
                        .filter(|sp| sp.name.starts_with("gdn_chunk_wy"))
                        .map(|sp| sp.gpu_secs * 1e3)
                        .sum();
                    let sc_ms: f64 = passes
                        .iter()
                        .flat_map(|p| p.kernels.iter())
                        .filter(|sp| sp.name.starts_with("gdn_chunk_scan"))
                        .map(|sp| sp.gpu_secs * 1e3)
                        .sum();
                    by_wy[idx].push(wy_ms);
                    by_scan[idx].push(sc_ms);
                    by_name[idx].push(wy_ms + sc_ms);
                }
            }
        }
        for (idx, name) in names.iter().enumerate() {
            let mut ms = by_name[idx].clone();
            let mut wys = by_wy[idx].clone();
            let mut scs = by_scan[idx].clone();
            ms.sort_by(|x, y| x.total_cmp(y));
            wys.sort_by(|x, y| x.total_cmp(y));
            scs.sort_by(|x, y| x.total_cmp(y));
            let n = ms.len();
            assert!(n > 0, "no dispatches of {name} recorded for M={m}");
            eprintln!(
                "  {name:18}: min {:.3} ms, med {:.3} ms (wy {:.3} + scan {:.3})",
                ms[0],
                ms[n / 2],
                wys[n / 2],
                scs[n / 2],
            );
        }
    }
}

/// The decode step kernel as decode runs it: a chain of one dispatch per
/// GDN layer (36 distinct states), a barrier between, in one concurrent
/// pass. Prints the microseconds per dispatch (best of several passes) and
/// the state traffic it implies for every kernel in `LILY_GDN_STEP_KERNELS`
/// (comma separated; default: the shipped kernel), the order rotated per
/// pass; `LILY_GDN_STEP_HEADS` sets the head count (default 48). Run with
/// `--ignored --nocapture`.
#[test]
#[ignore = "timing only"]
fn gdn_step_chain_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let h: usize = std::env::var("LILY_GDN_STEP_HEADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(48);
    let (hk, dim, layers) = (h / 3, GDN_HEAD_DIM, 36usize);
    let scale = 1.0 / (dim as f32).sqrt();
    let mut rng = StdRng::seed_from_u64(7);
    let names: Vec<String> = std::env::var("LILY_GDN_STEP_KERNELS")
        .map(|v| v.split(',').map(str::to_string).collect())
        .unwrap_or_else(|_| vec!["gdn_step_gated".to_string()]);
    let names: Vec<&'static str> =
        names.into_iter().map(|n| &*Box::leak(n.into_boxed_str())).collect();
    let t_a_log = Tensor::from_f32(&ctx, &random_vec(&mut rng, h, -2.0, 0.5), &[h])
        .expect("a_log");
    let t_dt_bias =
        Tensor::from_f32_as_bf16(&ctx, &random_vec(&mut rng, h, -0.5, 0.5), &[h])
            .expect("dt");
    let t_norm_w = Tensor::from_f32(&ctx, &random_vec(&mut rng, dim, 0.5, 1.5), &[dim])
        .expect("norm_w");
    let t_qkv = Tensor::from_f32_as_bf16(
        &ctx,
        &random_vec(&mut rng, (2 * hk + h) * dim, -1.0, 1.0),
        &[2 * hk + h, dim],
    )
    .expect("qkv");
    let t_a = Tensor::from_f32_as_bf16(&ctx, &random_vec(&mut rng, h, -1.0, 1.0), &[h])
        .expect("a");
    let t_b = Tensor::from_f32_as_bf16(&ctx, &random_vec(&mut rng, h, -1.0, 1.0), &[h])
        .expect("b");
    let t_z = Tensor::from_f32_as_bf16(
        &ctx,
        &random_vec(&mut rng, h * dim, -1.0, 1.0),
        &[h, dim],
    )
    .expect("z");
    let out = Tensor::zeros(&ctx, &[h, dim], DType::BF16).expect("out");
    let states: Vec<Tensor> = (0..layers)
        .map(|_| Tensor::zeros(&ctx, &[h, dim, dim], DType::F32).expect("state"))
        .collect();
    let rounds = 7;
    let mut best = vec![f64::INFINITY; names.len()];
    for round in 0..rounds {
        for k in 0..names.len() {
            let which = (round + k) % names.len();
            let pass = ctx.begin_concurrent().expect("pass");
            for state in &states {
                gdn_step_gated_named(
                    &ctx,
                    &pass,
                    names[which],
                    &t_qkv,
                    &t_a,
                    &t_b,
                    &t_a_log,
                    &t_dt_bias,
                    state,
                    &t_z,
                    &t_norm_w,
                    &out,
                    scale,
                    hk,
                    1e-6,
                    GdnGate::Sigmoid,
                )
                .expect(names[which]);
                pass.level_barrier(&[&out]).expect("barrier");
            }
            let done = pass.commit().expect("commit").wait_retain().expect("wait");
            let t = done.timing().expect("timing");
            let secs = t.gpu_end_secs - t.gpu_start_secs;
            if round > 0 {
                best[which] = best[which].min(secs / layers as f64);
            }
        }
    }
    let bytes = 2.0 * (h * dim * dim * 4) as f64;
    for (name, secs) in names.iter().zip(&best) {
        eprintln!(
            "{name}: {:.2} us per dispatch in the chain ({:.0} GB/s of state read+write)",
            secs * 1e6,
            bytes / secs / 1e9
        );
    }
}

/// The bandwidth the decode step's state traffic (read + write of 36 f32
/// `[48, 128, 128]` states, one dispatch per layer with a barrier between)
/// reaches for a range of grid shapes, through a streaming kernel with no
/// compute: threadgroups of `C * RG` threads, one per (head, column group
/// of `C` columns), each thread walking `128 / RG` rows. Run with
/// `--ignored --nocapture`.
#[test]
#[ignore = "timing only"]
fn gdn_state_stream_timing() {
    let ctx = MetalContext::new().expect("metal context");
    let (h, dim, layers) = (48usize, GDN_HEAD_DIM, 36usize);
    let states: Vec<Tensor> = (0..layers)
        .map(|_| Tensor::zeros(&ctx, &[h, dim, dim], DType::F32).expect("state"))
        .collect();
    let out = Tensor::zeros(&ctx, &[dim], DType::F32).expect("out");
    let pipeline = ctx
        .pipeline("gdn_state_stream", TEST_SOURCE, MslVersion::V3_1)
        .expect("kernel");
    let shapes: [(usize, usize); 10] = [
        (128, 1),
        (128, 2),
        (128, 4),
        (128, 8),
        (64, 2),
        (64, 4),
        (32, 1),
        (32, 4),
        (32, 16),
        (16, 8),
    ];
    let decay = 0.99f32;
    let mut best = vec![f64::INFINITY; shapes.len()];
    for round in 0..6 {
        for k in 0..shapes.len() {
            let which = (round + k) % shapes.len();
            let (c, rg) = shapes[which];
            let pass = ctx.begin_concurrent().expect("pass");
            for state in &states {
                pass.dispatch_at(
                    &pipeline,
                    &[state.binding(), out.binding()],
                    &[&u32_bytes(c), &u32_bytes(rg), &decay.to_ne_bytes()],
                    Grid::Threadgroups {
                        groups: (h * (dim / c), 1, 1),
                        threadgroup: (c * rg, 1, 1),
                    },
                )
                .expect("dispatch");
                pass.level_barrier(&[&out]).expect("barrier");
            }
            let done = pass.commit().expect("commit").wait_retain().expect("wait");
            let t = done.timing().expect("timing");
            if round > 0 {
                best[which] = best[which]
                    .min((t.gpu_end_secs - t.gpu_start_secs) / layers as f64);
            }
        }
    }
    let bytes = 2.0 * (h * dim * dim * 4) as f64;
    for ((c, rg), secs) in shapes.iter().zip(&best) {
        eprintln!(
            "C={c:>3} RG={rg:>2} ({:>4} threadgroups x {:>4} threads): {:.2} us per dispatch, {:.0} GB/s",
            h * (dim / c),
            c * rg,
            secs * 1e6,
            bytes / secs / 1e9
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn gdn_verify_regscan_matches_unfused_bit_for_bit() {
    let ctx = MetalContext::new().expect("metal context");
    let mut rng = StdRng::seed_from_u64(4242);
    let mut rand_vec = |n: usize, lo: f32, hi: f32| -> Vec<f32> {
        (0..n).map(|_| rng.gen_range(lo..hi)).collect()
    };
    let (h, hk, dim) = (4usize, 2usize, GDN_HEAD_DIM);
    let c = (2 * hk + h) * dim;
    let scale = 1.0 / (dim as f32).sqrt();
    let a_log = rand_vec(h, -2.0, 0.5);
    let dt_bias = rand_vec(h, -1.0, 1.0);
    let init_state = rand_vec(h * dim * dim, -0.2, 0.2);
    let t_alog = Tensor::from_f32(&ctx, &a_log, &[h]).unwrap();
    let t_dt = Tensor::from_f32_as_bf16(&ctx, &dt_bias, &[h]).unwrap();

    for m in [1usize, 4, 8, 16] {
        let qkv = rand_vec(m * c, -0.5, 0.5);
        let a = rand_vec(m * h, -1.0, 1.0);
        let b = rand_vec(m * h, -1.0, 1.0);
        let t_qkv = Tensor::from_f32_as_bf16(&ctx, &qkv, &[m, c]).unwrap();
        let t_a = Tensor::from_f32_as_bf16(&ctx, &a, &[m, h]).unwrap();
        let t_b = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).unwrap();
        let staging = staging_tensors(&ctx, m, hk, h);

        let st_ref = Tensor::from_f32(&ctx, &init_state, &[h, dim, dim]).unwrap();
        let out_ref = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).unwrap();
        let mid_ref = (m > 1)
            .then(|| Tensor::zeros(&ctx, &[m - 1, h, dim, dim], DType::F32).unwrap());

        let st_fused = Tensor::from_f32(&ctx, &init_state, &[h, dim, dim]).unwrap();
        let out_fused = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).unwrap();
        let mid_fused = (m > 1)
            .then(|| Tensor::zeros(&ctx, &[m - 1, h, dim, dim], DType::F32).unwrap());

        // Run unfused (`gdn_qk_l2norm` + `gdn_gates` + `gdn_prefill_regscan`).
        let pass = ctx.begin().unwrap();
        gdn_qk_l2norm(&ctx, &pass, &t_qkv, &staging.qk_norm, scale, hk, h).unwrap();
        gdn_gates(
            &ctx,
            &pass,
            &t_a,
            &t_b,
            &t_alog,
            &t_dt,
            &staging.decay,
            &staging.beta,
        )
        .unwrap();
        pass.level_barrier(&[&staging.qk_norm, &staging.decay, &staging.beta]).unwrap();
        let regscan =
            ctx.pipeline("gdn_prefill_regscan", SOURCE, MslVersion::V3_1).unwrap();
        pass.dispatch_at(
            &regscan,
            &[
                t_qkv.binding(),
                staging.qk_norm.binding(),
                staging.decay.binding(),
                staging.beta.binding(),
                st_ref.binding(),
                out_ref.binding(),
                mid_ref.as_ref().unwrap_or(&st_ref).binding(),
            ],
            &[
                &u32_bytes(m),
                &u32_bytes(h),
                &u32_bytes(h / hk),
                &u32_bytes(if m > 1 { m - 1 } else { 0 }),
            ],
            Grid::Threadgroups { groups: (h, dim / 16, 1), threadgroup: (32, 4, 1) },
        )
        .unwrap();
        pass.commit_wait().unwrap();

        // Run fused (`gdn_verify_regscan`) via `gdn_prefill_scan_named`.
        let pass = ctx.begin().unwrap();
        gdn_prefill_scan_named(
            &ctx,
            &pass,
            &t_qkv,
            &t_a,
            &t_b,
            &t_alog,
            &t_dt,
            &staging.staging(),
            &st_fused,
            &out_fused,
            scale,
            hk,
            mid_fused.as_ref(),
            GDN_VERIFY_KERNEL,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        assert_eq!(out_fused.raw_bytes(), out_ref.raw_bytes(), "m={m} out mismatch");
        cpu_ref::assert_close(
            &st_fused.to_f32().unwrap(),
            &st_ref.to_f32().unwrap(),
            1e-6,
            1e-6,
        );
        if let (Some(mf), Some(mr)) = (&mid_fused, &mid_ref) {
            cpu_ref::assert_close(
                &mf.to_f32().unwrap(),
                &mr.to_f32().unwrap(),
                1e-6,
                1e-6,
            );
        }
    }

    // Input validations must reject short `dt_bias` and wrong dtypes before
    // routing into the fused `gdn_verify_regscan` shader.
    let m = 4usize;
    let t_qkv = Tensor::zeros(&ctx, &[m, c], DType::BF16).unwrap();
    let t_a = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
    let t_b = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
    let st = Tensor::zeros(&ctx, &[h, dim, dim], DType::F32).unwrap();
    let out = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).unwrap();
    let staging = staging_tensors(&ctx, m, hk, h);
    let short_dt = Tensor::zeros(&ctx, &[1], DType::BF16).unwrap();
    let f32_qkv = Tensor::zeros(&ctx, &[m, c], DType::F32).unwrap();
    let f32_a = Tensor::zeros(&ctx, &[m, h], DType::F32).unwrap();
    let f32_b = Tensor::zeros(&ctx, &[m, h], DType::F32).unwrap();
    let f32_dt = Tensor::zeros(&ctx, &[h], DType::F32).unwrap();
    let f32_out = Tensor::zeros(&ctx, &[m, h, dim], DType::F32).unwrap();
    let pass = ctx.begin().unwrap();
    assert!(
        gdn_prefill_scan_named(
            &ctx,
            &pass,
            &f32_qkv,
            &t_a,
            &t_b,
            &t_alog,
            &t_dt,
            &staging.staging(),
            &st,
            &out,
            scale,
            hk,
            None,
            GDN_VERIFY_KERNEL,
        )
        .is_err(),
        "F32 qkv must be rejected before fused dispatch"
    );
    assert!(
        gdn_prefill_scan_named(
            &ctx,
            &pass,
            &t_qkv,
            &t_a,
            &f32_b,
            &t_alog,
            &t_dt,
            &staging.staging(),
            &st,
            &out,
            scale,
            hk,
            None,
            GDN_VERIFY_KERNEL,
        )
        .is_err(),
        "F32 b must be rejected before fused dispatch"
    );
    assert!(
        gdn_prefill_scan_named(
            &ctx,
            &pass,
            &t_qkv,
            &t_a,
            &t_b,
            &t_alog,
            &t_dt,
            &staging.staging(),
            &st,
            &f32_out,
            scale,
            hk,
            None,
            GDN_VERIFY_KERNEL,
        )
        .is_err(),
        "F32 out must be rejected before fused dispatch"
    );
    assert!(
        gdn_prefill_scan_named(
            &ctx,
            &pass,
            &t_qkv,
            &t_a,
            &t_b,
            &t_alog,
            &short_dt,
            &staging.staging(),
            &st,
            &out,
            scale,
            hk,
            None,
            GDN_VERIFY_KERNEL,
        )
        .is_err(),
        "short dt_bias must be rejected before fused dispatch"
    );
    assert!(
        gdn_prefill_scan_named(
            &ctx,
            &pass,
            &t_qkv,
            &f32_a,
            &t_b,
            &t_alog,
            &t_dt,
            &staging.staging(),
            &st,
            &out,
            scale,
            hk,
            None,
            GDN_VERIFY_KERNEL,
        )
        .is_err(),
        "F32 a must be rejected before fused dispatch"
    );
    assert!(
        gdn_prefill_scan_named(
            &ctx,
            &pass,
            &t_qkv,
            &t_a,
            &t_b,
            &t_alog,
            &f32_dt,
            &staging.staging(),
            &st,
            &out,
            scale,
            hk,
            None,
            GDN_VERIFY_KERNEL,
        )
        .is_err(),
        "F32 dt_bias must be rejected before fused dispatch"
    );
    pass.commit_wait().unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn gdn_step_conv_gated_fused_matches_unfused() {
    let ctx = MetalContext::new().expect("metal context");
    if ctx.max_workgroup_invocations() < 1024 {
        return;
    }
    let (hk, h, dim) = (4usize, 8usize, GDN_HEAD_DIM);
    let c = (2 * hk + h) * dim;
    let scale = (dim as f32).sqrt().recip();
    let eps = 1e-6f32;
    let mut rng = StdRng::seed_from_u64(9001);

    let conv_w = random_vec(&mut rng, 4 * c, -0.5, 0.5);
    let win_init = random_vec(&mut rng, 3 * c, -0.5, 0.5);
    let state_init = random_vec(&mut rng, h * dim * dim, -0.1, 0.1);
    let a_log = random_vec(&mut rng, h, -1.0, 0.5);
    let dt_bias = random_vec(&mut rng, h, -0.5, 0.5);
    let norm_w = random_vec(&mut rng, dim, 0.5, 1.5);

    let t_cw = Tensor::from_f32_as_bf16(&ctx, &conv_w, &[4, c]).unwrap();
    let t_alog = Tensor::from_f32(&ctx, &a_log, &[h]).unwrap();
    let t_dt = Tensor::from_f32_as_bf16(&ctx, &dt_bias, &[h]).unwrap();
    let t_nw = Tensor::from_f32(&ctx, &norm_w, &[dim]).unwrap();

    for gate_act in [GdnGate::Silu, GdnGate::Sigmoid] {
        let win_ref = Tensor::from_f32_as_bf16(&ctx, &win_init, &[c, 3]).unwrap();
        let win_fus = Tensor::from_f32_as_bf16(&ctx, &win_init, &[c, 3]).unwrap();
        let st_ref = Tensor::from_f32(&ctx, &state_init, &[h, dim, dim]).unwrap();
        let st_fus = Tensor::from_f32(&ctx, &state_init, &[h, dim, dim]).unwrap();

        for _step in 0..3 {
            let qkv = random_vec(&mut rng, c, -0.5, 0.5);
            let a = random_vec(&mut rng, h, -1.0, 1.0);
            let b = random_vec(&mut rng, h, -1.0, 1.0);
            let z = random_vec(&mut rng, h * dim, -1.0, 1.0);
            let t_qkv = Tensor::from_f32_as_bf16(&ctx, &qkv, &[c]).unwrap();
            let t_a = Tensor::from_f32_as_bf16(&ctx, &a, &[h]).unwrap();
            let t_b = Tensor::from_f32_as_bf16(&ctx, &b, &[h]).unwrap();
            let t_z = Tensor::from_f32_as_bf16(&ctx, &z, &[h, dim]).unwrap();
            let qkv_conv = Tensor::zeros(&ctx, &[c], DType::BF16).unwrap();
            let out_ref = Tensor::zeros(&ctx, &[h, dim], DType::BF16).unwrap();
            let out_fus = Tensor::zeros(&ctx, &[h, dim], DType::BF16).unwrap();

            let pass = ctx.begin().unwrap();
            conv1d_step(&ctx, &pass, &win_ref, &t_qkv, &t_cw, &qkv_conv).unwrap();
            pass.level_barrier(&[&qkv_conv, &win_ref]).unwrap();
            gdn_step_gated_fused(
                &ctx, &pass, &qkv_conv, &t_a, &t_b, &t_alog, &t_dt, &st_ref, &t_z,
                &t_nw, &out_ref, scale, hk, eps, gate_act,
            )
            .unwrap();
            let did = gdn_step_conv_gated_fused(
                &ctx, &pass, &t_qkv, &win_fus, &t_cw, &t_a, &t_b, &t_alog, &t_dt,
                &st_fus, &t_z, &t_nw, &out_fus, scale, hk, eps, gate_act,
            )
            .unwrap();
            assert!(did);
            pass.commit_wait().unwrap();

            assert_eq!(win_ref.contents(), win_fus.contents(), "conv window diverged");
            cpu_ref::assert_close(
                &out_fus.to_f32().unwrap(),
                &out_ref.to_f32().unwrap(),
                2e-2,
                2e-2,
            );
            cpu_ref::assert_close(
                &st_fus.to_f32().unwrap(),
                &st_ref.to_f32().unwrap(),
                1e-4,
                1e-4,
            );
        }
    }
}

/// A one-row prefill runs the verifier even with drafting off. Give each
/// subgroup a nonzero KV partial and a zero output partial, so overwriting
/// any KV partial early changes the recurrent state by a visible amount.
#[cfg(target_os = "linux")]
#[test]
fn gdn_last_prompt_row_keeps_all_four_kv_partials() {
    let ctx = MetalContext::new().unwrap();
    if ctx.max_workgroup_invocations() < 512 {
        return;
    }
    let (hk, h, dim) = (16, 48, GDN_HEAD_DIM);
    let c = (2 * hk + h) * dim;
    let mut qkv = vec![0.0; c];
    // Four identical nonzero keys per head normalize to 1/2 each.
    for k in qkv[hk * dim..2 * hk * dim].iter_mut().step_by(dim / 4) {
        *k = 1.0;
    }
    let input = Tensor::from_f32_as_bf16(&ctx, &qkv, &[1, c]).unwrap();
    let weights = Tensor::from_f32_as_bf16(&ctx, &vec![1.0; 4 * c], &[4, c]).unwrap();
    let win = Tensor::zeros(&ctx, &[c, 3], DType::BF16).unwrap();
    let next = Tensor::zeros(&ctx, &[c, 3], DType::BF16).unwrap();
    let zero = Tensor::zeros(&ctx, &[h], DType::BF16).unwrap();
    let log = Tensor::zeros(&ctx, &[h], DType::F32).unwrap();
    let z = Tensor::zeros(&ctx, &[1, h, dim], DType::BF16).unwrap();
    let norm = Tensor::from_f32(&ctx, &vec![1.0; dim], &[dim]).unwrap();
    let out = Tensor::zeros(&ctx, &[1, h, dim], DType::BF16).unwrap();
    let initial = vec![1.0f32; h * dim * dim];
    let state = Tensor::zeros(&ctx, &[h, dim, dim], DType::F32).unwrap();

    // Decay and beta are 1/2. The four partials sum to 1, so with V=0
    // the update subtracts 1/4 from the decayed state at each nonzero key.
    let mut expected = vec![0.5; initial.len()];
    for row in expected.chunks_exact_mut(dim).step_by(dim / 4) {
        row.fill(0.25);
    }
    // The order in which the four subgroups finish can vary per dispatch.
    for _ in 0..32 {
        state.write_bytes(bytemuck::cast_slice(&initial)).unwrap();
        let pass = ctx.begin().unwrap();
        assert!(
            gdn_verify_conv_gated_fused(
                &ctx,
                &pass,
                &input,
                &win,
                &next,
                &weights,
                &zero,
                &zero,
                &log,
                &zero,
                &state,
                &z,
                &norm,
                &out,
                (dim as f32).sqrt().recip(),
                hk,
                GdnVerifyRollback::None,
                None,
                false,
                1e-6,
                GdnGate::Sigmoid,
            )
            .unwrap()
        );
        pass.commit_wait().unwrap();
        cpu_ref::assert_close(&state.to_f32().unwrap(), &expected, 1e-5, 1e-5);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn gdn_verify_conv_gated_fused_matches_unfused() {
    let ctx = MetalContext::new().expect("metal context");
    if ctx.max_workgroup_invocations() < 512 {
        return;
    }
    let (hk, h, dim) = (4usize, 8usize, GDN_HEAD_DIM);
    let c = (2 * hk + h) * dim;
    let scale = (dim as f32).sqrt().recip();
    let eps = 1e-6f32;
    let mut rng = StdRng::seed_from_u64(9002);

    let conv_w = random_vec(&mut rng, 4 * c, -0.5, 0.5);
    let win_init = random_vec(&mut rng, 3 * c, -0.5, 0.5);
    let state_init = random_vec(&mut rng, h * dim * dim, -0.1, 0.1);
    let a_log = random_vec(&mut rng, h, -1.0, 0.5);
    let dt_bias = random_vec(&mut rng, h, -0.5, 0.5);
    let norm_w = random_vec(&mut rng, dim, 0.5, 1.5);

    let t_cw = Tensor::from_f32_as_bf16(&ctx, &conv_w, &[4, c]).unwrap();
    let t_alog = Tensor::from_f32(&ctx, &a_log, &[h]).unwrap();
    let t_dt = Tensor::from_f32_as_bf16(&ctx, &dt_bias, &[h]).unwrap();
    let t_nw = Tensor::from_f32(&ctx, &norm_w, &[dim]).unwrap();

    for m in [1usize, 2, 4, 6, 12, 16] {
        let qkv = random_vec(&mut rng, m * c, -0.5, 0.5);
        let a = random_vec(&mut rng, m * h, -1.0, 1.0);
        let b = random_vec(&mut rng, m * h, -1.0, 1.0);
        let z = random_vec(&mut rng, m * h * dim, -1.0, 1.0);
        let t_qkv = Tensor::from_f32_as_bf16(&ctx, &qkv, &[m, c]).unwrap();
        let t_a = Tensor::from_f32_as_bf16(&ctx, &a, &[m, h]).unwrap();
        let t_b = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).unwrap();
        let t_z = Tensor::from_f32_as_bf16(&ctx, &z, &[m, h, dim]).unwrap();

        let win_in = Tensor::from_f32_as_bf16(&ctx, &win_init, &[c, 3]).unwrap();
        let win_out_ref = Tensor::zeros(&ctx, &[c, 3], DType::BF16).unwrap();
        let win_out_fus = Tensor::zeros(&ctx, &[c, 3], DType::BF16).unwrap();
        let qkv_conv = Tensor::zeros(&ctx, &[m, c], DType::BF16).unwrap();
        let st_ref = Tensor::from_f32(&ctx, &state_init, &[h, dim, dim]).unwrap();
        let st_fus = Tensor::from_f32(&ctx, &state_init, &[h, dim, dim]).unwrap();
        let mid_ref = Tensor::zeros(&ctx, &[m, h, dim, dim], DType::F32).unwrap();
        let mid_fus = Tensor::zeros(&ctx, &[m, h, dim, dim], DType::F32).unwrap();
        let conv_in_fus = Tensor::zeros(&ctx, &[m, c], DType::BF16).unwrap();
        let gdn_out_ref = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).unwrap();
        let out_ref = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).unwrap();
        let out_fus = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).unwrap();
        let staging = staging_tensors(&ctx, m, hk, h);

        let pass = ctx.begin().unwrap();
        conv1d_prefill(&ctx, &pass, &win_in, &win_out_ref, &t_qkv, &t_cw, &qkv_conv)
            .unwrap();
        pass.level_barrier(&[&qkv_conv, &win_out_ref]).unwrap();
        gdn_prefill_mid(
            &ctx,
            &pass,
            &qkv_conv,
            &t_a,
            &t_b,
            &t_alog,
            &t_dt,
            &staging.staging(),
            &st_ref,
            &gdn_out_ref,
            scale,
            hk,
            Some(&mid_ref),
        )
        .unwrap();
        pass.level_barrier(&[&gdn_out_ref, &st_ref]).unwrap();
        gated_rmsnorm(
            &ctx,
            &pass,
            &gdn_out_ref,
            &t_z,
            &t_nw,
            &out_ref,
            eps,
            GdnGate::Sigmoid,
        )
        .unwrap();
        let did = gdn_verify_conv_gated_fused(
            &ctx,
            &pass,
            &t_qkv,
            &win_in,
            &win_out_fus,
            &t_cw,
            &t_a,
            &t_b,
            &t_alog,
            &t_dt,
            &st_fus,
            &t_z,
            &t_nw,
            &out_fus,
            scale,
            hk,
            GdnVerifyRollback::Mid(&mid_fus),
            Some(&conv_in_fus),
            false,
            eps,
            GdnGate::Sigmoid,
        )
        .unwrap();
        assert!(did);
        pass.commit_wait().unwrap();

        assert_eq!(win_out_ref.contents(), win_out_fus.contents(), "m={m} win_out");
        assert_eq!(t_qkv.contents(), conv_in_fus.contents(), "m={m} conv_in_out");
        cpu_ref::assert_close(
            &out_fus.to_f32().unwrap(),
            &out_ref.to_f32().unwrap(),
            2e-2,
            2e-2,
        );
        cpu_ref::assert_close(
            &st_fus.to_f32().unwrap(),
            &st_ref.to_f32().unwrap(),
            1e-4,
            1e-4,
        );
        cpu_ref::assert_close(
            &mid_fus.to_f32().unwrap(),
            &mid_ref.to_f32().unwrap(),
            1e-4,
            1e-4,
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn gdn_verify_matches_decode_and_rollback_bitwise() {
    check_verify_rows_bitwise(true);
}

/// Prompt rows round normalized Q/K to BF16. Replay them one at a time so
/// no shared partials survive between rows in the reference dispatches.
#[cfg(target_os = "linux")]
#[test]
fn gdn_verify_coalesced_matches_single_rows_and_rollback_bitwise() {
    check_verify_rows_bitwise(false);
}

#[cfg(target_os = "linux")]
fn check_verify_rows_bitwise(decode_precision: bool) {
    let ctx = MetalContext::new().expect("metal context");
    let required = if decode_precision { 1024 } else { 512 };
    if ctx.max_workgroup_invocations() < required {
        return;
    }
    let (hk, h, dim) = (4usize, 8usize, GDN_HEAD_DIM);
    let c = (2 * hk + h) * dim;
    let scale = (dim as f32).sqrt().recip();
    let eps = 1e-6f32;
    let mut rng = StdRng::seed_from_u64(9003);

    let conv_w = random_vec(&mut rng, 4 * c, -0.5, 0.5);
    let win_init = random_vec(&mut rng, 3 * c, -0.5, 0.5);
    let state_init = random_vec(&mut rng, h * dim * dim, -0.1, 0.1);
    let a_log = random_vec(&mut rng, h, -1.0, 0.5);
    let dt_bias = random_vec(&mut rng, h, -0.5, 0.5);
    let norm_w = random_vec(&mut rng, dim, 0.5, 1.5);

    let t_cw = Tensor::from_f32_as_bf16(&ctx, &conv_w, &[4, c]).unwrap();
    let t_alog = Tensor::from_f32(&ctx, &a_log, &[h]).unwrap();
    let t_dt = Tensor::from_f32_as_bf16(&ctx, &dt_bias, &[h]).unwrap();
    let t_nw = Tensor::from_f32(&ctx, &norm_w, &[dim]).unwrap();

    // Append odd widths to preserve the original seeded decode cases.
    for m in [1usize, 2, 4, 6, 8, 16, 3, 7] {
        let qkv = random_vec(&mut rng, m * c, -0.5, 0.5);
        let a = random_vec(&mut rng, m * h, -1.0, 1.0);
        let b = random_vec(&mut rng, m * h, -1.0, 1.0);
        let z = random_vec(&mut rng, m * h * dim, -1.0, 1.0);
        let t_qkv = Tensor::from_f32_as_bf16(&ctx, &qkv, &[m, c]).unwrap();
        let t_a = Tensor::from_f32_as_bf16(&ctx, &a, &[m, h]).unwrap();
        let t_b = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).unwrap();
        let t_z = Tensor::from_f32_as_bf16(&ctx, &z, &[m, h, dim]).unwrap();

        let mut win = Tensor::from_f32_as_bf16(&ctx, &win_init, &[c, 3]).unwrap();
        let win_in = Tensor::from_f32_as_bf16(&ctx, &win_init, &[c, 3]).unwrap();
        let win_out = Tensor::zeros(&ctx, &[c, 3], DType::BF16).unwrap();
        let st = Tensor::from_f32(&ctx, &state_init, &[h, dim, dim]).unwrap();
        let verify_st = Tensor::from_f32(&ctx, &state_init, &[h, dim, dim]).unwrap();
        let mid = Tensor::zeros(&ctx, &[m - 1, h, dim, dim], DType::F32).unwrap();
        let out = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).unwrap();
        let step = Tensor::zeros(&ctx, &[h, dim], DType::BF16).unwrap();
        let pass = ctx.begin().unwrap();
        assert!(
            gdn_verify_conv_gated_fused(
                &ctx,
                &pass,
                &t_qkv,
                &win_in,
                &win_out,
                &t_cw,
                &t_a,
                &t_b,
                &t_alog,
                &t_dt,
                &verify_st,
                &t_z,
                &t_nw,
                &out,
                scale,
                hk,
                GdnVerifyRollback::Mid(&mid),
                None,
                decode_precision,
                eps,
                GdnGate::Sigmoid,
            )
            .unwrap()
        );
        pass.commit_wait().unwrap();
        let mut next = win_in;
        for r in 0..m {
            let row = |t: &Tensor, n| t.view(r * n, &[n]).unwrap();
            let pass = ctx.begin().unwrap();
            if decode_precision {
                assert!(
                    gdn_step_conv_gated_fused(
                        &ctx,
                        &pass,
                        &row(&t_qkv, c),
                        &win,
                        &t_cw,
                        &row(&t_a, h),
                        &row(&t_b, h),
                        &t_alog,
                        &t_dt,
                        &st,
                        &row(&t_z, h * dim),
                        &t_nw,
                        &step,
                        scale,
                        hk,
                        eps,
                        GdnGate::Sigmoid,
                    )
                    .unwrap()
                );
            } else {
                assert!(
                    gdn_verify_conv_gated_fused(
                        &ctx,
                        &pass,
                        &row(&t_qkv, c),
                        &win,
                        &next,
                        &t_cw,
                        &row(&t_a, h),
                        &row(&t_b, h),
                        &t_alog,
                        &t_dt,
                        &st,
                        &row(&t_z, h * dim),
                        &t_nw,
                        &step,
                        scale,
                        hk,
                        GdnVerifyRollback::None,
                        None,
                        false,
                        eps,
                        GdnGate::Sigmoid,
                    )
                    .unwrap()
                );
                std::mem::swap(&mut win, &mut next);
            }
            pass.commit_wait().unwrap();
            let saved =
                if r + 1 == m { verify_st.clone() } else { row(&mid, h * dim * dim) };
            assert!(saved.contents() == st.contents(), "state m={m} row={r}");
            assert!(
                row(&out, h * dim).contents() == step.contents(),
                "output m={m} row={r}"
            );
        }
        assert!(win_out.contents() == win.contents(), "window m={m}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn gdn_verify_packed_matches_decode_bit_exact() {
    let ctx = MetalContext::new().expect("metal context");
    if ctx.max_workgroup_invocations() < 1024 {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x6D4_9AC4);
    let (h, hk, dim) = (8usize, 4usize, 128usize);
    let vpk = h / hk;
    let c = (2 * hk + h) * dim;
    let scale = (dim as f32).powf(-0.5);
    let eps = 1e-6f32;
    let cw: Vec<f32> = (0..4 * c).map(|_| rng.gen_range(-0.5..0.5)).collect();
    let alog: Vec<f32> = (0..h).map(|_| rng.gen_range(-1.0..0.5)).collect();
    let dt: Vec<f32> = (0..h).map(|_| rng.gen_range(-0.5..0.5)).collect();
    let nw: Vec<f32> = (0..dim).map(|_| rng.gen_range(0.5..1.5)).collect();
    let t_cw = Tensor::from_f32_as_bf16(&ctx, &cw, &[4, c]).unwrap();
    let t_alog = Tensor::from_f32(&ctx, &alog, &[h]).unwrap();
    let t_dt = Tensor::from_f32_as_bf16(&ctx, &dt, &[h]).unwrap();
    let t_nw = Tensor::from_f32(&ctx, &nw, &[dim]).unwrap();
    let p_base =
        ctx.pipeline("gdn_verify_conv_gated_decode", SOURCE, MslVersion::V3_1).unwrap();
    let p_pack = ctx
        .pipeline("gdn_verify_conv_gated_decode_packed", SOURCE, MslVersion::V3_1)
        .unwrap();

    for m in [1usize, 2, 4, 5, 8, 16] {
        let qkv: Vec<f32> = (0..m * c).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let a: Vec<f32> = (0..m * h).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let b: Vec<f32> = (0..m * h).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let z: Vec<f32> = (0..m * h * dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let win_init: Vec<f32> = (0..c * 3).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let state_init: Vec<f32> =
            (0..h * dim * dim).map(|_| rng.gen_range(-0.2..0.2)).collect();
        let t_qkv = Tensor::from_f32_as_bf16(&ctx, &qkv, &[m, c]).unwrap();
        let t_a = Tensor::from_f32_as_bf16(&ctx, &a, &[m, h]).unwrap();
        let t_b = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).unwrap();
        let t_z = Tensor::from_f32_as_bf16(&ctx, &z, &[m, h, dim]).unwrap();
        let win_in = Tensor::from_f32_as_bf16(&ctx, &win_init, &[c, 3]).unwrap();

        let mid_count = m.saturating_sub(1);
        let save_conv = m == 5 || m == 16;
        let save_before = m == 4 || m == 8;
        let eff_mid = if save_before { 0 } else { mid_count };
        let flags = (GdnGate::Sigmoid as usize)
            | if save_conv { 0x10000 } else { 0 }
            | if save_before { 0x20000 } else { 0 };
        let run_one = |pipe: &crate::metal::Kernel| {
            let win_out = Tensor::zeros(&ctx, &[c, 3], DType::BF16).unwrap();
            let st = Tensor::from_f32(&ctx, &state_init, &[h, dim, dim]).unwrap();
            let mid = Tensor::zeros(&ctx, &[mid_count.max(1), h, dim, dim], DType::F32)
                .unwrap();
            let state_before = Tensor::zeros(&ctx, &[h, dim, dim], DType::F32).unwrap();
            let gates_out = Tensor::zeros(&ctx, &[m, 2, h], DType::F32).unwrap();
            let conv_out = Tensor::zeros(&ctx, &[m, c], DType::BF16).unwrap();
            let out = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).unwrap();
            let pass = ctx.begin().unwrap();
            pass.dispatch_at(
                pipe,
                &[
                    t_qkv.binding(),
                    win_in.binding(),
                    win_out.binding(),
                    t_cw.binding(),
                    t_a.binding(),
                    t_b.binding(),
                    t_alog.binding(),
                    t_dt.binding(),
                    st.binding(),
                    t_z.binding(),
                    t_nw.binding(),
                    out.binding(),
                    if save_before { state_before.binding() } else { mid.binding() },
                    if save_conv { conv_out.binding() } else { t_qkv.binding() },
                    if save_before { gates_out.binding() } else { t_alog.binding() },
                ],
                &[
                    &scale.to_ne_bytes(),
                    &u32_bytes(m),
                    &u32_bytes(h),
                    &u32_bytes(vpk),
                    &u32_bytes(eff_mid),
                    &eps.to_ne_bytes(),
                    &u32_bytes(flags),
                ],
                Grid::Threadgroups { groups: (h, 1, 1), threadgroup: (512, 1, 1) },
            )
            .unwrap();
            pass.commit_wait().unwrap();
            (win_out, st, mid, out, conv_out, state_before, gates_out)
        };

        let (w_b, s_b, m_b, o_b, c_b, sb_b, g_b) = run_one(&p_base);
        let (w_p, s_p, m_p, o_p, c_p, sb_p, g_p) = run_one(&p_pack);
        assert_eq!(w_p.contents(), w_b.contents(), "win_out m={m}");
        assert_eq!(s_p.contents(), s_b.contents(), "state m={m}");
        assert_eq!(m_p.contents(), m_b.contents(), "mid m={m}");
        assert_eq!(o_p.contents(), o_b.contents(), "out m={m}");
        if save_conv {
            assert_eq!(c_p.contents(), t_qkv.contents(), "conv_in m={m}");
            assert_eq!(c_p.contents(), c_b.contents(), "conv_in base vs packed m={m}");
        }
        if save_before {
            assert_eq!(
                sb_b.contents(),
                bytemuck::cast_slice::<f32, u8>(&state_init),
                "state_before base m={m}"
            );
            assert_eq!(sb_p.contents(), sb_b.contents(), "state_before packed m={m}");
            assert_eq!(g_p.contents(), g_b.contents(), "gates_out packed m={m}");
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn gdn_rollback_replay_matches_mid_state_bit_exact() {
    let ctx = MetalContext::new().expect("metal context");
    if ctx.max_workgroup_invocations() < 512 {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x6D4_9E91);
    let (layers, hk, h, dim) = (3usize, 4usize, 8usize, GDN_HEAD_DIM);
    let c = (2 * hk + h) * dim;
    let scale = (dim as f32).sqrt().recip();
    let eps = 1e-6f32;

    let conv_ws: Vec<Tensor> = (0..layers)
        .map(|_| {
            let v = random_vec(&mut rng, 4 * c, -0.5, 0.5);
            Tensor::from_f32_as_bf16(&ctx, &v, &[4, c]).unwrap()
        })
        .collect();
    let a_logs: Vec<Tensor> = (0..layers)
        .map(|_| {
            let v = random_vec(&mut rng, h, -1.0, 0.5);
            Tensor::from_f32(&ctx, &v, &[h]).unwrap()
        })
        .collect();
    let dt_biases: Vec<Tensor> = (0..layers)
        .map(|_| {
            let v = random_vec(&mut rng, h, -0.5, 0.5);
            Tensor::from_f32_as_bf16(&ctx, &v, &[h]).unwrap()
        })
        .collect();
    let norm_ws: Vec<Tensor> = (0..layers)
        .map(|_| {
            let v = random_vec(&mut rng, dim, 0.5, 1.5);
            Tensor::from_f32(&ctx, &v, &[dim]).unwrap()
        })
        .collect();

    let precisions: &[bool] =
        if ctx.max_workgroup_invocations() >= 1024 { &[true, false] } else { &[false] };

    for &decode_precision in precisions {
        for m in [2usize, 5, 8, 16] {
            let mut win_ins = Vec::with_capacity(layers);
            let mut states_mid = Vec::with_capacity(layers);
            let mut states_rep = Vec::with_capacity(layers);
            let mut states_before = Vec::with_capacity(layers);
            let mut mids = Vec::with_capacity(layers);
            let mut conv_ins = Vec::with_capacity(layers);
            let mut gates_outs = Vec::with_capacity(layers);

            for l in 0..layers {
                let qkv = random_vec(&mut rng, m * c, -0.5, 0.5);
                let a = random_vec(&mut rng, m * h, -1.0, 1.0);
                let b = random_vec(&mut rng, m * h, -1.0, 1.0);
                let z = random_vec(&mut rng, m * h * dim, -1.0, 1.0);
                let win_init = random_vec(&mut rng, 3 * c, -0.5, 0.5);
                let state_init = random_vec(&mut rng, h * dim * dim, -0.2, 0.2);

                let t_qkv = Tensor::from_f32_as_bf16(&ctx, &qkv, &[m, c]).unwrap();
                let t_a = Tensor::from_f32_as_bf16(&ctx, &a, &[m, h]).unwrap();
                let t_b = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).unwrap();
                let t_z = Tensor::from_f32_as_bf16(&ctx, &z, &[m, h, dim]).unwrap();
                let win_in =
                    Tensor::from_f32_as_bf16(&ctx, &win_init, &[c, 3]).unwrap();
                let win_out_mid = Tensor::zeros(&ctx, &[c, 3], DType::BF16).unwrap();
                let win_out_rep = Tensor::zeros(&ctx, &[c, 3], DType::BF16).unwrap();
                let st_mid =
                    Tensor::from_f32(&ctx, &state_init, &[h, dim, dim]).unwrap();
                let st_rep =
                    Tensor::from_f32(&ctx, &state_init, &[h, dim, dim]).unwrap();
                let st_before =
                    Tensor::zeros(&ctx, &[h, dim, dim], DType::F32).unwrap();
                let mid =
                    Tensor::zeros(&ctx, &[m - 1, h, dim, dim], DType::F32).unwrap();
                let conv_in = Tensor::zeros(&ctx, &[m, c], DType::BF16).unwrap();
                let gates_out = Tensor::zeros(&ctx, &[m, 2, h], DType::F32).unwrap();
                let out_mid = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).unwrap();
                let out_rep = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).unwrap();

                let pass = ctx.begin().unwrap();
                assert!(
                    gdn_verify_conv_gated_fused(
                        &ctx,
                        &pass,
                        &t_qkv,
                        &win_in,
                        &win_out_mid,
                        &conv_ws[l],
                        &t_a,
                        &t_b,
                        &a_logs[l],
                        &dt_biases[l],
                        &st_mid,
                        &t_z,
                        &norm_ws[l],
                        &out_mid,
                        scale,
                        hk,
                        GdnVerifyRollback::Mid(&mid),
                        None,
                        decode_precision,
                        eps,
                        GdnGate::Sigmoid,
                    )
                    .unwrap()
                );
                assert!(
                    gdn_verify_conv_gated_fused(
                        &ctx,
                        &pass,
                        &t_qkv,
                        &win_in,
                        &win_out_rep,
                        &conv_ws[l],
                        &t_a,
                        &t_b,
                        &a_logs[l],
                        &dt_biases[l],
                        &st_rep,
                        &t_z,
                        &norm_ws[l],
                        &out_rep,
                        scale,
                        hk,
                        GdnVerifyRollback::Replay {
                            state_before: &st_before,
                            gates_out: &gates_out,
                        },
                        Some(&conv_in),
                        decode_precision,
                        eps,
                        GdnGate::Sigmoid,
                    )
                    .unwrap()
                );
                pass.commit_wait().unwrap();

                assert_eq!(
                    win_out_rep.contents(),
                    win_out_mid.contents(),
                    "win_out l={l} m={m}"
                );
                assert_eq!(out_rep.contents(), out_mid.contents(), "out l={l} m={m}");
                assert_eq!(
                    st_rep.contents(),
                    st_mid.contents(),
                    "final state l={l} m={m}"
                );
                assert_eq!(conv_in.contents(), t_qkv.contents(), "conv_in l={l} m={m}");

                win_ins.push(win_in);
                states_mid.push(st_mid);
                states_rep.push(st_rep);
                states_before.push(st_before);
                mids.push(mid);
                conv_ins.push(conv_in);
                gates_outs.push(gates_out);
            }

            let mut addrs: Vec<u64> = Vec::with_capacity(layers * 6);
            for l in 0..layers {
                let addr = |t: &Tensor| {
                    let (b, o) = t.binding();
                    b.address() + o as u64
                };
                addrs.extend_from_slice(&[
                    addr(&states_before[l]),
                    addr(&states_rep[l]),
                    addr(&win_ins[l]),
                    addr(&conv_ins[l]),
                    addr(&conv_ws[l]),
                    addr(&gates_outs[l]),
                ]);
            }
            let ptrs = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&addrs),
                &[layers * 12],
                DType::U32,
            )
            .unwrap();

            // Check full accept (keep == m: leaves final state untouched) and every
            // partial accept (keep = 1..m) using both GPU and host keep arguments,
            // including a second narrower rollback from the untouched `state_before`.
            let keeps: Vec<usize> = (1..=m).rev().collect();
            for (step_idx, &keep) in keeps.iter().enumerate() {
                let keep_gpu = Tensor::from_bytes(
                    &ctx,
                    bytemuck::cast_slice(&[keep as u32]),
                    &[1],
                    DType::U32,
                )
                .unwrap();
                let pass = ctx.begin().unwrap();
                let pos = if step_idx % 2 == 0 {
                    Pos::gpu(&keep_gpu, 1, m)
                } else {
                    Pos::host(keep)
                };
                gdn_rollback_replay_batched(
                    &ctx,
                    &pass,
                    &ptrs,
                    layers,
                    m,
                    h,
                    hk,
                    pos,
                    decode_precision,
                )
                .unwrap();
                pass.commit_wait().unwrap();

                let per_state_bytes = h * dim * dim * 4;
                for l in 0..layers {
                    if keep == m {
                        assert_eq!(
                            states_rep[l].contents(),
                            states_mid[l].contents(),
                            "full-accept state prec={decode_precision} l={l} m={m}"
                        );
                    } else {
                        let off = (keep - 1) * per_state_bytes;
                        let want = &mids[l].contents()[off..off + per_state_bytes];
                        assert_eq!(
                            states_rep[l].contents(),
                            want,
                            "replay state prec={decode_precision} l={l} m={m} keep={keep}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn gdn_verify_packed_timing() {
    let ctx = MetalContext::new().expect("metal context");
    if ctx.max_workgroup_invocations() < 1024 {
        return;
    }
    let mut rng = StdRng::seed_from_u64(0x6D4_7131);
    let (h, hk, dim, m, n_layers) = (32usize, 16usize, 128usize, 8usize, 30usize);
    let vpk = h / hk;
    let c = (2 * hk + h) * dim;
    let mid_count = m - 1;
    let scale = (dim as f32).powf(-0.5);
    let eps = 1e-6f32;
    let t_qkv = Tensor::zeros(&ctx, &[m, c], DType::BF16).unwrap();
    let win_in = Tensor::zeros(&ctx, &[c, 3], DType::BF16).unwrap();
    let win_out = Tensor::zeros(&ctx, &[c, 3], DType::BF16).unwrap();
    let t_cw = Tensor::zeros(&ctx, &[4, c], DType::BF16).unwrap();
    let t_a = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
    let t_b = Tensor::zeros(&ctx, &[m, h], DType::BF16).unwrap();
    let t_alog = Tensor::zeros(&ctx, &[h], DType::F32).unwrap();
    let t_dt = Tensor::zeros(&ctx, &[h], DType::BF16).unwrap();
    let t_z = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).unwrap();
    let t_nw = Tensor::zeros(&ctx, &[dim], DType::F32).unwrap();
    let out = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).unwrap();
    let conv_in = Tensor::zeros(&ctx, &[m, c], DType::BF16).unwrap();
    let gates_out = Tensor::zeros(&ctx, &[m, 2, h], DType::F32).unwrap();
    let states: Vec<Tensor> = (0..n_layers)
        .map(|_| {
            let v: Vec<f32> =
                (0..h * dim * dim).map(|_| rng.gen_range(-0.1..0.1)).collect();
            Tensor::from_f32(&ctx, &v, &[h, dim, dim]).unwrap()
        })
        .collect();
    let states_before: Vec<Tensor> = (0..n_layers)
        .map(|_| Tensor::zeros(&ctx, &[h, dim, dim], DType::F32).unwrap())
        .collect();
    let mids: Vec<Tensor> = (0..4)
        .map(|_| Tensor::zeros(&ctx, &[mid_count, h, dim, dim], DType::F32).unwrap())
        .collect();
    let p_base =
        ctx.pipeline("gdn_verify_conv_gated_decode", SOURCE, MslVersion::V3_1).unwrap();
    let p_pack = ctx
        .pipeline("gdn_verify_conv_gated_decode_packed", SOURCE, MslVersion::V3_1)
        .unwrap();

    let mut replay_addrs: Vec<u64> = Vec::with_capacity(n_layers * 6);
    let addr = |t: &Tensor| {
        let (b, o) = t.binding();
        b.address() + o as u64
    };
    for l in 0..n_layers {
        replay_addrs.extend_from_slice(&[
            addr(&states_before[l]),
            addr(&states[l]),
            addr(&win_in),
            addr(&conv_in),
            addr(&t_cw),
            addr(&gates_out),
        ]);
    }
    let replay_ptrs = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&replay_addrs),
        &[n_layers * 12],
        DType::U32,
    )
    .unwrap();
    let mut copy_addrs: Vec<u64> = Vec::with_capacity(n_layers * 2);
    for l in 0..n_layers {
        copy_addrs.push(addr(&mids[l % 4]));
        copy_addrs.push(addr(&states[l]));
    }
    let copy_ptrs = Tensor::from_bytes(
        &ctx,
        bytemuck::cast_slice(&copy_addrs),
        &[n_layers * 4],
        DType::U32,
    )
    .unwrap();

    let run_verify = |pipe: &crate::metal::Kernel, replay_mode: bool| {
        let t0 = std::time::Instant::now();
        let pass = ctx.begin().unwrap();
        let flags = (GdnGate::Sigmoid as usize)
            | 0x10000
            | if replay_mode { 0x20000 } else { 0 };
        let mc = if replay_mode { 0usize } else { mid_count };
        for i in 0..n_layers {
            let mid_or_before = if replay_mode {
                states_before[i].binding()
            } else {
                mids[i % 4].binding()
            };
            pass.dispatch_at(
                pipe,
                &[
                    t_qkv.binding(),
                    win_in.binding(),
                    win_out.binding(),
                    t_cw.binding(),
                    t_a.binding(),
                    t_b.binding(),
                    t_alog.binding(),
                    t_dt.binding(),
                    states[i].binding(),
                    t_z.binding(),
                    t_nw.binding(),
                    out.binding(),
                    mid_or_before,
                    conv_in.binding(),
                    gates_out.binding(),
                ],
                &[
                    &scale.to_ne_bytes(),
                    &u32_bytes(m),
                    &u32_bytes(h),
                    &u32_bytes(vpk),
                    &u32_bytes(mc),
                    &eps.to_ne_bytes(),
                    &u32_bytes(flags),
                ],
                Grid::Threadgroups { groups: (h, 1, 1), threadgroup: (512, 1, 1) },
            )
            .unwrap();
        }
        pass.commit_wait().unwrap();
        t0.elapsed().as_secs_f64() * 1e3
    };

    let run_replay = |keep: usize| {
        let t0 = std::time::Instant::now();
        let pass = ctx.begin().unwrap();
        gdn_rollback_replay_batched(
            &ctx,
            &pass,
            &replay_ptrs,
            n_layers,
            m,
            h,
            hk,
            Pos::host(keep),
            true,
        )
        .unwrap();
        pass.commit_wait().unwrap();
        t0.elapsed().as_secs_f64() * 1e3
    };

    let run_copy = |accepted: usize| {
        let t0 = std::time::Instant::now();
        let pass = ctx.begin().unwrap();
        crate::kernels::spec::copy_row_batched(
            &ctx,
            &pass,
            &copy_ptrs,
            n_layers,
            h * dim * dim,
            mid_count,
            crate::kernels::Arg::Const(accepted),
        )
        .unwrap();
        pass.commit_wait().unwrap();
        t0.elapsed().as_secs_f64() * 1e3
    };

    // Warmup all variants.
    for _ in 0..2 {
        run_verify(&p_base, false);
        run_verify(&p_pack, false);
        run_verify(&p_base, true);
        run_verify(&p_pack, true);
        run_replay(4);
        run_copy(3);
    }

    // Interleaved repeats (median of 7 rounds).
    let mut base_mid = Vec::new();
    let mut pack_mid = Vec::new();
    let mut base_rep = Vec::new();
    let mut pack_rep = Vec::new();
    let mut rb_replay = Vec::new();
    let mut rb_copy = Vec::new();
    for _ in 0..7 {
        base_mid.push(run_verify(&p_base, false));
        pack_mid.push(run_verify(&p_pack, false));
        base_rep.push(run_verify(&p_base, true));
        pack_rep.push(run_verify(&p_pack, true));
        rb_replay.push(run_replay(4));
        rb_copy.push(run_copy(3));
    }
    let median = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    let bm = median(base_mid);
    let pm = median(pack_mid);
    let br = median(base_rep);
    let pr = median(pack_rep);
    let rr = median(rb_replay);
    let rc = median(rb_copy);
    println!(
        "GDN 30 layers m=8 H=32 (interleaved median of 7): \
         verify base(mid=7)={bm:.3}ms pack(mid=7)={pm:.3}ms | \
         base(replay)={br:.3}ms pack(replay)={pr:.3}ms | \
         rollback copy={rc:.3}ms replay(keep=4)={rr:.3}ms"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn gdn_step_gated_coalesced_fast_matches_conv_gated() {
    let ctx = MetalContext::new().expect("metal context");
    if ctx.max_workgroup_invocations() < 1024 {
        return;
    }
    for (hk, h) in [(4usize, 8usize), (2usize, 8usize)] {
        let dim = GDN_HEAD_DIM;
        let c = (2 * hk + h) * dim;
        let scale = (dim as f32).sqrt().recip();
        let eps = 1e-6f32;
        let mut rng = StdRng::seed_from_u64(9002 + hk as u64);

        let conv_w = random_vec(&mut rng, 4 * c, -0.5, 0.5);
        let win_init = random_vec(&mut rng, 3 * c, -0.5, 0.5);
        let state_init = random_vec(&mut rng, h * dim * dim, -0.1, 0.1);
        let a_log = random_vec(&mut rng, h, -1.0, 0.5);
        let dt_bias = random_vec(&mut rng, h, -0.5, 0.5);
        let norm_w = random_vec(&mut rng, dim, 0.5, 1.5);

        let t_cw = Tensor::from_f32_as_bf16(&ctx, &conv_w, &[4, c]).unwrap();
        let t_alog = Tensor::from_f32(&ctx, &a_log, &[h]).unwrap();
        let t_dt = Tensor::from_f32_as_bf16(&ctx, &dt_bias, &[h]).unwrap();
        let t_nw = Tensor::from_f32(&ctx, &norm_w, &[dim]).unwrap();

        for gate_act in [GdnGate::Silu, GdnGate::Sigmoid] {
            let win_ref = Tensor::from_f32_as_bf16(&ctx, &win_init, &[c, 3]).unwrap();
            let win_fast = Tensor::from_f32_as_bf16(&ctx, &win_init, &[c, 3]).unwrap();
            let st_ref = Tensor::from_f32(&ctx, &state_init, &[h, dim, dim]).unwrap();
            let st_fast = Tensor::from_f32(&ctx, &state_init, &[h, dim, dim]).unwrap();

            for _step in 0..3 {
                let qkv = random_vec(&mut rng, c, -0.5, 0.5);
                let a = random_vec(&mut rng, h, -1.0, 1.0);
                let b = random_vec(&mut rng, h, -1.0, 1.0);
                let z = random_vec(&mut rng, h * dim, -1.0, 1.0);
                let t_qkv = Tensor::from_f32_as_bf16(&ctx, &qkv, &[c]).unwrap();
                let t_a = Tensor::from_f32_as_bf16(&ctx, &a, &[h]).unwrap();
                let t_b = Tensor::from_f32_as_bf16(&ctx, &b, &[h]).unwrap();
                let t_z = Tensor::from_f32_as_bf16(&ctx, &z, &[h, dim]).unwrap();
                let qkv_conv = Tensor::zeros(&ctx, &[c], DType::BF16).unwrap();
                let out_ref = Tensor::zeros(&ctx, &[h, dim], DType::BF16).unwrap();
                let out_fast = Tensor::zeros(&ctx, &[h, dim], DType::BF16).unwrap();

                let pass = ctx.begin().unwrap();
                if h == 2 * hk {
                    assert!(
                        gdn_step_conv_gated_fused(
                            &ctx, &pass, &t_qkv, &win_ref, &t_cw, &t_a, &t_b, &t_alog,
                            &t_dt, &st_ref, &t_z, &t_nw, &out_ref, scale, hk, eps,
                            gate_act,
                        )
                        .unwrap()
                    );
                } else {
                    let qkv_conv_ref = Tensor::zeros(&ctx, &[c], DType::BF16).unwrap();
                    conv1d_step(&ctx, &pass, &win_ref, &t_qkv, &t_cw, &qkv_conv_ref)
                        .unwrap();
                    pass.level_barrier(&[&qkv_conv_ref, &win_ref]).unwrap();
                    gdn_step_gated_fused(
                        &ctx,
                        &pass,
                        &qkv_conv_ref,
                        &t_a,
                        &t_b,
                        &t_alog,
                        &t_dt,
                        &st_ref,
                        &t_z,
                        &t_nw,
                        &out_ref,
                        scale,
                        hk,
                        eps,
                        gate_act,
                    )
                    .unwrap();
                }
                conv1d_step(&ctx, &pass, &win_fast, &t_qkv, &t_cw, &qkv_conv).unwrap();
                pass.level_barrier(&[&qkv_conv, &win_fast]).unwrap();
                assert!(
                    gdn_step_gated_coalesced_fast(
                        &ctx, &pass, &qkv_conv, &t_a, &t_b, &t_alog, &t_dt, &st_fast,
                        &t_z, &t_nw, &out_fast, scale, hk, eps, gate_act,
                    )
                    .unwrap()
                );
                pass.commit_wait().unwrap();

                if h == 2 * hk {
                    assert_eq!(
                        out_fast.raw_bytes(),
                        out_ref.raw_bytes(),
                        "out hk={hk}"
                    );
                    assert_eq!(
                        st_fast.raw_bytes(),
                        st_ref.raw_bytes(),
                        "state hk={hk}"
                    );
                } else {
                    cpu_ref::assert_close(
                        &out_fast.to_f32().unwrap(),
                        &out_ref.to_f32().unwrap(),
                        2e-2,
                        2e-2,
                    );
                    cpu_ref::assert_close(
                        &st_fast.to_f32().unwrap(),
                        &st_ref.to_f32().unwrap(),
                        1e-5,
                        1e-5,
                    );
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn gdn_deferred_commit_matches_eager_and_mid() {
    let ctx = MetalContext::new().expect("metal context");
    if ctx.max_workgroup_invocations() < 512 {
        return;
    }
    let dim = GDN_HEAD_DIM;
    let scale = (dim as f32).sqrt().recip();
    let eps = 1e-6f32;
    let layers = 2usize;

    for (hk, h, decode_precision, gate_act) in [
        (2usize, 4usize, false, GdnGate::Silu),
        (2usize, 4usize, true, GdnGate::Sigmoid),
        (2usize, 6usize, false, GdnGate::Sigmoid),
    ] {
        if decode_precision && ctx.max_workgroup_invocations() < 1024 {
            continue;
        }
        let c = (2 * hk + h) * dim;
        let mut rng = StdRng::seed_from_u64(0xDEF0_1234 + (hk * 17 + h) as u64);

        let mut conv_ws = Vec::new();
        let mut a_logs = Vec::new();
        let mut dt_biases = Vec::new();
        let mut norm_ws = Vec::new();
        for _ in 0..layers {
            conv_ws.push(
                Tensor::from_f32_as_bf16(
                    &ctx,
                    &random_vec(&mut rng, 4 * c, -0.4, 0.4),
                    &[4, c],
                )
                .unwrap(),
            );
            a_logs.push(
                Tensor::from_f32(&ctx, &random_vec(&mut rng, h, -1.5, 0.5), &[h])
                    .unwrap(),
            );
            dt_biases.push(
                Tensor::from_f32_as_bf16(
                    &ctx,
                    &random_vec(&mut rng, h, -0.5, 0.5),
                    &[h],
                )
                .unwrap(),
            );
            norm_ws.push(
                Tensor::from_f32(&ctx, &random_vec(&mut rng, dim, 0.5, 1.5), &[dim])
                    .unwrap(),
            );
        }

        for m in [4usize, 16, 64] {
            let mut win_ins = Vec::new();
            let mut states_init = Vec::new();
            let mut states_def = Vec::new();
            let mut states_eager = Vec::new();
            let mut kv_outs = Vec::new();
            let mut gates_outs = Vec::new();
            let mut mids = Vec::new();
            let mut qkvs = Vec::new();
            let mut a_vec = Vec::new();
            let mut b_vec = Vec::new();
            let mut z_vec = Vec::new();

            for l in 0..layers {
                let qkv = random_vec(&mut rng, m * c, -0.5, 0.5);
                let a = random_vec(&mut rng, m * h, -1.0, 1.0);
                let b = random_vec(&mut rng, m * h, -1.0, 1.0);
                let z = random_vec(&mut rng, m * h * dim, -1.0, 1.0);
                let win_init = random_vec(&mut rng, 3 * c, -0.5, 0.5);
                let st_init = random_vec(&mut rng, h * dim * dim, -0.2, 0.2);

                let t_qkv = Tensor::from_f32_as_bf16(&ctx, &qkv, &[m, c]).unwrap();
                let t_a = Tensor::from_f32_as_bf16(&ctx, &a, &[m, h]).unwrap();
                let t_b = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).unwrap();
                let t_z = Tensor::from_f32_as_bf16(&ctx, &z, &[m, h, dim]).unwrap();
                let win_in =
                    Tensor::from_f32_as_bf16(&ctx, &win_init, &[c, 3]).unwrap();
                let win_out_def = Tensor::zeros(&ctx, &[c, 3], DType::BF16).unwrap();
                let win_out_eager = Tensor::zeros(&ctx, &[c, 3], DType::BF16).unwrap();
                let t_st_init =
                    Tensor::from_f32(&ctx, &st_init, &[h, dim, dim]).unwrap();
                let st_def = Tensor::from_f32(&ctx, &st_init, &[h, dim, dim]).unwrap();
                let st_eager =
                    Tensor::from_f32(&ctx, &st_init, &[h, dim, dim]).unwrap();
                let kv_out =
                    Tensor::zeros(&ctx, &[m, 2 * h, dim], DType::BF16).unwrap();
                let gates_out = Tensor::zeros(&ctx, &[m, 3, h], DType::F32).unwrap();
                let mid = Tensor::zeros(&ctx, &[m, h, dim, dim], DType::F32).unwrap();
                let out_def = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).unwrap();
                let out_eager = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).unwrap();

                let pass = ctx.begin().unwrap();
                assert!(
                    gdn_verify_conv_gated_fused(
                        &ctx,
                        &pass,
                        &t_qkv,
                        &win_in,
                        &win_out_eager,
                        &conv_ws[l],
                        &t_a,
                        &t_b,
                        &a_logs[l],
                        &dt_biases[l],
                        &st_eager,
                        &t_z,
                        &norm_ws[l],
                        &out_eager,
                        scale,
                        hk,
                        GdnVerifyRollback::Mid(&mid),
                        None,
                        decode_precision,
                        eps,
                        gate_act,
                    )
                    .unwrap()
                );
                assert!(
                    gdn_verify_conv_gated_fused(
                        &ctx,
                        &pass,
                        &t_qkv,
                        &win_in,
                        &win_out_def,
                        &conv_ws[l],
                        &t_a,
                        &t_b,
                        &a_logs[l],
                        &dt_biases[l],
                        &st_def,
                        &t_z,
                        &norm_ws[l],
                        &out_def,
                        scale,
                        hk,
                        GdnVerifyRollback::Deferred {
                            kv_out: &kv_out,
                            gates_out: &gates_out,
                        },
                        None,
                        decode_precision,
                        eps,
                        gate_act,
                    )
                    .unwrap()
                );
                pass.commit_wait().unwrap();

                // Verify must leave live state untouched in Deferred mode, while
                // matching eager output and conv window bit for bit.
                assert_eq!(
                    st_def.raw_bytes(),
                    t_st_init.raw_bytes(),
                    "deferred verify must not mutate live state (m={m} l={l})"
                );
                assert_eq!(
                    win_out_def.raw_bytes(),
                    win_out_eager.raw_bytes(),
                    "win_out mismatch (m={m} l={l})"
                );
                assert_eq!(
                    out_def.raw_bytes(),
                    out_eager.raw_bytes(),
                    "out mismatch (m={m} l={l})"
                );

                // For M = 64, also verify the tiled fused output against an
                // independent CPU reference loop.
                if m == 64 && l == 0 && !decode_precision {
                    let (rqkv, ra, rb) = (
                        cpu_ref::round_bf16(&qkv),
                        cpu_ref::round_bf16(&a),
                        cpu_ref::round_bf16(&b),
                    );
                    let rdt = cpu_ref::round_bf16(&dt_biases[l].to_f32().unwrap());
                    let rcw = cpu_ref::round_bf16(&conv_ws[l].to_f32().unwrap());
                    let rwin = cpu_ref::round_bf16(&win_init);
                    let ral = a_logs[l].to_f32().unwrap();
                    let rnw = norm_ws[l].to_f32().unwrap();
                    let rz = cpu_ref::round_bf16(&z);
                    let mut ref_st = st_init.clone();
                    let mut ref_win = rwin;
                    let mut ref_out = Vec::with_capacity(m * h * dim);
                    for tr in 0..m {
                        let row = &rqkv[tr * c..(tr + 1) * c];
                        let mut conv_row = vec![0.0f32; c];
                        for ch in 0..c {
                            let mut acc = 0.0f32;
                            acc += ref_win[ch * 3] * rcw[ch];
                            acc += ref_win[ch * 3 + 1] * rcw[c + ch];
                            acc += ref_win[ch * 3 + 2] * rcw[2 * c + ch];
                            acc += row[ch] * rcw[3 * c + ch];
                            let sig = 1.0f32 / (1.0f32 + (-acc).exp());
                            conv_row[ch] = acc * sig;
                            ref_win[ch * 3] = ref_win[ch * 3 + 1];
                            ref_win[ch * 3 + 1] = ref_win[ch * 3 + 2];
                            ref_win[ch * 3 + 2] = row[ch];
                        }
                        let conv_bf = cpu_ref::round_bf16(&conv_row);
                        let (decay, beta) = cpu_ref::gdn_gates(
                            &ral,
                            &ra[tr * h..(tr + 1) * h],
                            &rdt,
                            &rb[tr * h..(tr + 1) * h],
                        );
                        let raw_o = cpu_ref::gdn_step(
                            &conv_bf[..hk * dim],
                            &conv_bf[hk * dim..2 * hk * dim],
                            &conv_bf[2 * hk * dim..],
                            &mut ref_st,
                            &decay,
                            &beta,
                            scale,
                            h,
                            hk,
                            dim,
                            dim,
                        );
                        let raw_bf = cpu_ref::round_bf16(&raw_o);
                        for vh in 0..h {
                            let base = (tr * h + vh) * dim;
                            let o_slice = &raw_bf[vh * dim..(vh + 1) * dim];
                            let ss: f32 = o_slice.iter().map(|v| v * v).sum();
                            let inv = (ss / dim as f32 + eps).sqrt().recip();
                            for d in 0..dim {
                                let g = rz[base + d];
                                let sig = 1.0f32 / (1.0f32 + (-g).exp());
                                let act = match gate_act {
                                    GdnGate::Silu => g * sig,
                                    GdnGate::Sigmoid => sig,
                                };
                                ref_out.push(rnw[d] * o_slice[d] * inv * act);
                            }
                        }
                    }
                    cpu_ref::assert_close(
                        &out_def.to_f32().unwrap(),
                        &ref_out,
                        2e-2,
                        2e-2,
                    );
                }

                win_ins.push(win_in);
                states_init.push(t_st_init);
                states_def.push(st_def);
                states_eager.push(st_eager);
                kv_outs.push(kv_out);
                gates_outs.push(gates_out);
                mids.push(mid);
                qkvs.push(t_qkv);
                a_vec.push(t_a);
                b_vec.push(t_b);
                z_vec.push(t_z);
            }

            let mut addrs: Vec<u64> = Vec::with_capacity(layers * 3);
            for l in 0..layers {
                let addr = |t: &Tensor| {
                    let (b, o) = t.binding();
                    b.address() + o as u64
                };
                addrs.extend_from_slice(&[
                    addr(&states_def[l]),
                    addr(&kv_outs[l]),
                    addr(&gates_outs[l]),
                ]);
            }
            let ptrs = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&addrs),
                &[layers * 6],
                DType::U32,
            )
            .unwrap();

            let keeps = [0usize, 1, m / 2, m];
            for (idx, &keep) in keeps.iter().enumerate() {
                for l in 0..layers {
                    states_def[l].write_bytes(states_init[l].raw_bytes()).unwrap();
                }
                let keep_gpu = Tensor::from_bytes(
                    &ctx,
                    bytemuck::cast_slice(&[keep as u32]),
                    &[1],
                    DType::U32,
                )
                .unwrap();
                let pos = if idx % 2 == 0 {
                    Pos::gpu(&keep_gpu, 0, m)
                } else {
                    Pos::host(keep)
                };
                let pass = ctx.begin().unwrap();
                gdn_deferred_commit_batched(&ctx, &pass, &ptrs, layers, m, h, pos)
                    .unwrap();
                pass.commit_wait().unwrap();

                let per_state = h * dim * dim;
                for l in 0..layers {
                    if keep == 0 {
                        assert_eq!(
                            states_def[l].raw_bytes(),
                            states_init[l].raw_bytes(),
                            "keep=0 must leave state untouched (m={m} l={l})"
                        );
                    } else if keep == m {
                        assert_eq!(
                            states_def[l].raw_bytes(),
                            states_eager[l].raw_bytes(),
                            "keep=m mismatch (m={m} l={l} dp={decode_precision})"
                        );
                    } else {
                        let expected = mids[l]
                            .view((keep - 1) * per_state, &[h, dim, dim])
                            .unwrap();
                        assert_eq!(
                            states_def[l].raw_bytes(),
                            expected.raw_bytes(),
                            "keep={keep} mismatch (m={m} l={l} dp={decode_precision})"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn gdn_deferred_back_to_back_and_single_token_fallback() {
    let ctx = MetalContext::new().expect("metal context");
    if ctx.max_workgroup_invocations() < 1024 {
        return;
    }
    let (hk, h, dim) = (2usize, 4usize, GDN_HEAD_DIM);
    let c = (2 * hk + h) * dim;
    let scale = (dim as f32).sqrt().recip();
    let eps = 1e-6f32;
    let mut rng = StdRng::seed_from_u64(0xB2B_2026);

    let conv_w = Tensor::from_f32_as_bf16(
        &ctx,
        &random_vec(&mut rng, 4 * c, -0.4, 0.4),
        &[4, c],
    )
    .unwrap();
    let a_log =
        Tensor::from_f32(&ctx, &random_vec(&mut rng, h, -1.5, 0.5), &[h]).unwrap();
    let dt_bias =
        Tensor::from_f32_as_bf16(&ctx, &random_vec(&mut rng, h, -0.5, 0.5), &[h])
            .unwrap();
    let norm_w =
        Tensor::from_f32(&ctx, &random_vec(&mut rng, dim, 0.5, 1.5), &[dim]).unwrap();
    let st_init = random_vec(&mut rng, h * dim * dim, -0.15, 0.15);
    let win_init = random_vec(&mut rng, 3 * c, -0.4, 0.4);

    let st_def = Tensor::from_f32(&ctx, &st_init, &[h, dim, dim]).unwrap();
    let st_ref = Tensor::from_f32(&ctx, &st_init, &[h, dim, dim]).unwrap();
    let mut win_def = Tensor::from_f32_as_bf16(&ctx, &win_init, &[c, 3]).unwrap();
    let mut win_ref = Tensor::from_f32_as_bf16(&ctx, &win_init, &[c, 3]).unwrap();

    // Run two back-to-back deferred verifies (m=16 keep=7, m=64 keep=23) then
    // fall back to a single-token decode step (m=1).
    for (m, keep) in [(16usize, 7usize), (64usize, 23usize), (1usize, 1usize)] {
        let qkv = random_vec(&mut rng, m * c, -0.5, 0.5);
        let a = random_vec(&mut rng, m * h, -1.0, 1.0);
        let b = random_vec(&mut rng, m * h, -1.0, 1.0);
        let z = random_vec(&mut rng, m * h * dim, -1.0, 1.0);
        let t_qkv = Tensor::from_f32_as_bf16(&ctx, &qkv, &[m, c]).unwrap();
        let t_a = Tensor::from_f32_as_bf16(&ctx, &a, &[m, h]).unwrap();
        let t_b = Tensor::from_f32_as_bf16(&ctx, &b, &[m, h]).unwrap();
        let t_z = Tensor::from_f32_as_bf16(&ctx, &z, &[m, h, dim]).unwrap();
        let out_def = Tensor::zeros(&ctx, &[m, h, dim], DType::BF16).unwrap();
        let win_out_def = Tensor::zeros(&ctx, &[c, 3], DType::BF16).unwrap();

        let pass = ctx.begin().unwrap();
        if m > 1 {
            let kv_out = Tensor::zeros(&ctx, &[m, 2 * h, dim], DType::BF16).unwrap();
            let gates_out = Tensor::zeros(&ctx, &[m, 3, h], DType::F32).unwrap();
            assert!(
                gdn_verify_conv_gated_fused(
                    &ctx,
                    &pass,
                    &t_qkv,
                    &win_def,
                    &win_out_def,
                    &conv_w,
                    &t_a,
                    &t_b,
                    &a_log,
                    &dt_bias,
                    &st_def,
                    &t_z,
                    &norm_w,
                    &out_def,
                    scale,
                    hk,
                    GdnVerifyRollback::Deferred {
                        kv_out: &kv_out,
                        gates_out: &gates_out,
                    },
                    None,
                    true,
                    eps,
                    GdnGate::Sigmoid,
                )
                .unwrap()
            );
            let addr = |t: &Tensor| {
                let (buf, off) = t.binding();
                buf.address() + off as u64
            };
            let ptrs = Tensor::from_bytes(
                &ctx,
                bytemuck::cast_slice(&[addr(&st_def), addr(&kv_out), addr(&gates_out)]),
                &[6],
                DType::U32,
            )
            .unwrap();
            pass.level_barrier(&[&kv_out, &gates_out]).unwrap();
            gdn_deferred_commit_batched(&ctx, &pass, &ptrs, 1, m, h, Pos::host(keep))
                .unwrap();
            pass.commit_wait().unwrap();
            let next_win = Tensor::zeros(&ctx, &[c, 3], DType::BF16).unwrap();
            let p2 = ctx.begin().unwrap();
            conv_window_rollback(&ctx, &p2, &win_def, &t_qkv, &next_win, keep).unwrap();
            p2.commit_wait().unwrap();
            win_def = next_win;
        } else {
            assert!(
                gdn_verify_conv_gated_fused(
                    &ctx,
                    &pass,
                    &t_qkv,
                    &win_def,
                    &win_out_def,
                    &conv_w,
                    &t_a,
                    &t_b,
                    &a_log,
                    &dt_bias,
                    &st_def,
                    &t_z,
                    &norm_w,
                    &out_def,
                    scale,
                    hk,
                    GdnVerifyRollback::None,
                    None,
                    true,
                    eps,
                    GdnGate::Sigmoid,
                )
                .unwrap()
            );
            pass.commit_wait().unwrap();
            win_def = win_out_def;
        }

        // Reference: advance `st_ref` and `win_ref` row-by-row for the `keep`
        // committed rows using `gdn_verify_conv_gated_fused(M=1)`.
        for r in 0..keep {
            let qkv_r =
                Tensor::from_f32_as_bf16(&ctx, &qkv[r * c..(r + 1) * c], &[1, c])
                    .unwrap();
            let a_r = Tensor::from_f32_as_bf16(&ctx, &a[r * h..(r + 1) * h], &[1, h])
                .unwrap();
            let b_r = Tensor::from_f32_as_bf16(&ctx, &b[r * h..(r + 1) * h], &[1, h])
                .unwrap();
            let z_r = Tensor::from_f32_as_bf16(
                &ctx,
                &z[r * h * dim..(r + 1) * h * dim],
                &[1, h, dim],
            )
            .unwrap();
            let out_r = Tensor::zeros(&ctx, &[1, h, dim], DType::BF16).unwrap();
            let win_next = Tensor::zeros(&ctx, &[c, 3], DType::BF16).unwrap();
            let pass_r = ctx.begin().unwrap();
            assert!(
                gdn_verify_conv_gated_fused(
                    &ctx,
                    &pass_r,
                    &qkv_r,
                    &win_ref,
                    &win_next,
                    &conv_w,
                    &a_r,
                    &b_r,
                    &a_log,
                    &dt_bias,
                    &st_ref,
                    &z_r,
                    &norm_w,
                    &out_r,
                    scale,
                    hk,
                    GdnVerifyRollback::None,
                    None,
                    true,
                    eps,
                    GdnGate::Sigmoid,
                )
                .unwrap()
            );
            pass_r.commit_wait().unwrap();
            win_ref = win_next;
            let got_row = out_def.view(r * h * dim, &[h, dim]).unwrap();
            assert_eq!(
                got_row.raw_bytes(),
                out_r.raw_bytes(),
                "out row mismatch m={m} r={r}"
            );
        }
        assert_eq!(
            st_def.raw_bytes(),
            st_ref.raw_bytes(),
            "state mismatch after m={m} keep={keep}"
        );
        assert_eq!(
            win_def.raw_bytes(),
            win_ref.raw_bytes(),
            "conv window mismatch after m={m} keep={keep}"
        );
    }
}

/// Verifies `gated_rmsnorm_to_i8_g32_b_qs` matches both the unfused
/// `gated_rmsnorm` + `quant_bf16_to_i8_g32_b_qs` pair bit-for-bit and the
/// plain-Rust f32 CPU reference across `m = 1, 4, 8, 16, 17, 128, 130`,
/// both gate activations (`Silu`, `Sigmoid`), zero rows, and Inf/NaN rows.
#[cfg(target_os = "linux")]
#[test]
fn gated_rmsnorm_to_i8_g32_b_qs_matches_unfused_and_cpu_ref() {
    use crate::kernels::quant::{i8_b_qs_scratch_bytes, quant_bf16_to_i8_g32_b_qs};

    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix16_int8() {
        return;
    }
    let eps = 1e-6f32;
    let dim = GDN_HEAD_DIM;
    let mut rng = StdRng::seed_from_u64(4242);

    for (m, h, gate_act) in [
        (1usize, 4usize, GdnGate::Sigmoid),
        (4, 4, GdnGate::Silu),
        (8, 8, GdnGate::Sigmoid),
        (16, 8, GdnGate::Silu),
        (17, 4, GdnGate::Sigmoid),
        (128, 32, GdnGate::Sigmoid),
        (130, 8, GdnGate::Silu),
        (1024, 32, GdnGate::Silu),
    ] {
        let k = h * dim;
        let x_f32: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
        let g_f32: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-3.0f32..3.0)).collect();
        let w_f32: Vec<f32> = (0..dim).map(|_| rng.gen_range(0.5f32..1.5)).collect();

        let tx = Tensor::from_f32_as_bf16(&ctx, &x_f32, &[m, k]).unwrap();
        let tg = Tensor::from_f32_as_bf16(&ctx, &g_f32, &[m, k]).unwrap();
        let tw = Tensor::from_f32(&ctx, &w_f32, &[dim]).unwrap();
        let mid = Tensor::zeros(&ctx, &[m, k], DType::BF16).unwrap();

        let need_bytes = i8_b_qs_scratch_bytes(m, k).unwrap();
        let sc_ref =
            Tensor::zeros(&ctx, &[need_bytes.div_ceil(4)], DType::U32).unwrap();
        let sc_fused =
            Tensor::zeros(&ctx, &[need_bytes.div_ceil(4)], DType::U32).unwrap();

        let pass = ctx.begin().unwrap();
        gated_rmsnorm(&ctx, &pass, &tx, &tg, &tw, &mid, eps, gate_act).unwrap();
        pass.level_barrier(&[&mid]).unwrap();
        quant_bf16_to_i8_g32_b_qs(&ctx, &pass, &mid, &sc_ref).unwrap();
        gated_rmsnorm_to_i8_g32_b_qs(
            &ctx, &pass, &tx, &tg, &tw, &sc_fused, m, h, eps, gate_act,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        assert_eq!(
            sc_fused.raw_bytes(),
            sc_ref.raw_bytes(),
            "fused gated_rmsnorm_to_i8_g32_b_qs differed from unfused for m={m} h={h} gate={gate_act:?}"
        );

        // Cross-check against CPU f32 reference (`cpu_ref::gated_rmsnorm_with`).
        let x_bf = tx.to_f32().unwrap();
        let g_bf = tg.to_f32().unwrap();
        let act_fn: fn(f32) -> f32 = match gate_act {
            GdnGate::Sigmoid => |g| 1.0 / (1.0 + (-g).exp()),
            GdnGate::Silu => |g| g / (1.0 + (-g).exp()),
        };
        let cpu_out =
            cpu_ref::gated_rmsnorm_with(&x_bf, &g_bf, &w_f32, dim, eps, act_fn);
        let m_pad = m.div_ceil(16) * 16;
        let sx_off = (m_pad * k + 255) & !255;
        let meta_bytes = m_pad * (k / 32) * 4;
        let qs_off = (sx_off + meta_bytes + 255) & !255;
        let raw = sc_fused.raw_bytes();
        let sx_vals: &[f32] = bytemuck::cast_slice(&raw[sx_off..sx_off + meta_bytes]);
        let qs_vals: &[f32] = bytemuck::cast_slice(&raw[qs_off..qs_off + meta_bytes]);
        let k32 = k / 32;
        for row in 0..m.min(18) {
            let m_blk = row / 16;
            let row_local = row % 16;
            for g32 in 0..k32.min(16) {
                let mut amax = 0.0f32;
                let mut vals = [0.0f32; 32];
                for (j, slot) in vals.iter_mut().enumerate() {
                    let b =
                        half::bf16::from_f32(cpu_out[row * k + g32 * 32 + j]).to_f32();
                    *slot = b;
                    amax = amax.max(b.abs());
                }
                let (exp_sx, exp_inv) =
                    if amax > f32::from_bits(0x0d80_0000) && amax.is_finite() {
                        (amax / 127.0, 127.0 / amax)
                    } else {
                        (0.0, 0.0)
                    };
                let exp_qsum: i32 = vals
                    .iter()
                    .map(|&v| {
                        (v * exp_inv).clamp(-127.0, 127.0).round_ties_even() as i32
                    })
                    .sum();
                let idx = (m_blk * k32 + g32) * 16 + row_local;
                let rel = (sx_vals[idx] - exp_sx).abs() / exp_sx.abs().max(1e-6);
                assert!(
                    rel <= 2e-2,
                    "sx mismatch m={m} row={row} g32={g32}: gpu={} cpu={exp_sx}",
                    sx_vals[idx]
                );
                assert!(
                    (qs_vals[idx] - exp_qsum as f32).abs() <= 4.0,
                    "qs mismatch m={m} row={row} g32={g32}: gpu={} cpu={exp_qsum}",
                    qs_vals[idx]
                );
            }
        }
    }

    // Edge cases: all-zero row (amax <= 2^-100 -> 0) and Inf/NaN row (-> qNaN).
    let (m, h) = (4usize, 2usize);
    let k = h * dim;
    let mut x_edge = vec![0.0f32; m * k];
    let g_edge = vec![1.0f32; m * k];
    let w_edge = vec![1.0f32; dim];
    // Row 0: all zeros; Row 1: finite; Row 2: Inf at elem 0; Row 3: NaN at elem 35.
    x_edge[k..2 * k].fill(0.5);
    x_edge[2 * k] = f32::INFINITY;
    x_edge[3 * k + 35] = f32::NAN;
    let tx = Tensor::from_f32_as_bf16(&ctx, &x_edge, &[m, k]).unwrap();
    let tg = Tensor::from_f32_as_bf16(&ctx, &g_edge, &[m, k]).unwrap();
    let tw = Tensor::from_f32(&ctx, &w_edge, &[dim]).unwrap();
    let need_bytes = i8_b_qs_scratch_bytes(m, k).unwrap();
    let sc = Tensor::zeros(&ctx, &[need_bytes.div_ceil(4)], DType::U32).unwrap();
    let pass = ctx.begin().unwrap();
    gated_rmsnorm_to_i8_g32_b_qs(
        &ctx,
        &pass,
        &tx,
        &tg,
        &tw,
        &sc,
        m,
        h,
        eps,
        GdnGate::Sigmoid,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let m_pad = 16usize;
    let sx_off = (m_pad * k + 255) & !255;
    let meta_bytes = m_pad * (k / 32) * 4;
    let qs_off = (sx_off + meta_bytes + 255) & !255;
    let raw = sc.raw_bytes();
    let sx_u32: &[u32] = bytemuck::cast_slice(&raw[sx_off..sx_off + meta_bytes]);
    let qs_u32: &[u32] = bytemuck::cast_slice(&raw[qs_off..qs_off + meta_bytes]);
    // Row 0: zero scale and zero code sum.
    assert_eq!(sx_u32[0], 0u32);
    assert_eq!(qs_u32[0], 0u32);
    // Row 2 (Inf in head 0): qNaN in sx and qs for head 0 group 0.
    assert_eq!(sx_u32[2], 0x7fc0_0000u32);
    assert_eq!(qs_u32[2], 0x7fc0_0000u32);
    // Row 3 (NaN in head 0 group 1): qNaN in sx and qs for head 0 group 1.
    assert_eq!(sx_u32[16 + 3], 0x7fc0_0000u32);
    assert_eq!(qs_u32[16 + 3], 0x7fc0_0000u32);
}

/// Verifies `gated_rmsnorm_to_i8_g64_b_qs` matches both the unfused
/// `gated_rmsnorm` + `quant_bf16_to_i8_g64_b_qs` pair bit-for-bit and the
/// plain-Rust f32 CPU reference across `m = 1, 4, 8, 16, 17, 128, 130, 1024`,
/// both gate activations (`Silu`, `Sigmoid`), zero rows, Inf/NaN rows, and
/// scratch alignment guard.
#[cfg(target_os = "linux")]
#[test]
fn gated_rmsnorm_to_i8_g64_b_qs_matches_unfused_and_cpu_ref() {
    use crate::kernels::quant::{i8_b_qs_g64_scratch_bytes, quant_bf16_to_i8_g64_b_qs};

    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix16_int8() {
        return;
    }
    let eps = 1e-6f32;
    let dim = GDN_HEAD_DIM;
    let mut rng = StdRng::seed_from_u64(4264);

    for (m, h, gate_act) in [
        (1usize, 4usize, GdnGate::Sigmoid),
        (4, 4, GdnGate::Silu),
        (8, 8, GdnGate::Sigmoid),
        (16, 8, GdnGate::Silu),
        (17, 4, GdnGate::Sigmoid),
        (128, 32, GdnGate::Sigmoid),
        (130, 8, GdnGate::Silu),
        (1024, 32, GdnGate::Silu),
    ] {
        let k = h * dim;
        let x_f32: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
        let g_f32: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-3.0f32..3.0)).collect();
        let w_f32: Vec<f32> = (0..dim).map(|_| rng.gen_range(0.5f32..1.5)).collect();

        let tx = Tensor::from_f32_as_bf16(&ctx, &x_f32, &[m, k]).unwrap();
        let tg = Tensor::from_f32_as_bf16(&ctx, &g_f32, &[m, k]).unwrap();
        let tw = Tensor::from_f32(&ctx, &w_f32, &[dim]).unwrap();
        let mid = Tensor::zeros(&ctx, &[m, k], DType::BF16).unwrap();

        let need_bytes = i8_b_qs_g64_scratch_bytes(m, k).unwrap();
        let sc_ref =
            Tensor::zeros(&ctx, &[need_bytes.div_ceil(4)], DType::U32).unwrap();
        let sc_fused =
            Tensor::zeros(&ctx, &[need_bytes.div_ceil(4)], DType::U32).unwrap();

        let pass = ctx.begin().unwrap();
        gated_rmsnorm(&ctx, &pass, &tx, &tg, &tw, &mid, eps, gate_act).unwrap();
        pass.level_barrier(&[&mid]).unwrap();
        quant_bf16_to_i8_g64_b_qs(&ctx, &pass, &mid, &sc_ref).unwrap();
        gated_rmsnorm_to_i8_g64_b_qs(
            &ctx, &pass, &tx, &tg, &tw, &sc_fused, m, h, eps, gate_act,
        )
        .unwrap();
        pass.commit_wait().unwrap();

        assert_eq!(
            sc_fused.raw_bytes(),
            sc_ref.raw_bytes(),
            "fused gated_rmsnorm_to_i8_g64_b_qs differed from unfused for m={m} h={h} gate={gate_act:?}"
        );

        let x_bf = tx.to_f32().unwrap();
        let g_bf = tg.to_f32().unwrap();
        let act_fn: fn(f32) -> f32 = match gate_act {
            GdnGate::Sigmoid => |g| 1.0 / (1.0 + (-g).exp()),
            GdnGate::Silu => |g| g / (1.0 + (-g).exp()),
        };
        let cpu_out =
            cpu_ref::gated_rmsnorm_with(&x_bf, &g_bf, &w_f32, dim, eps, act_fn);
        let m_pad = m.div_ceil(16) * 16;
        let sx_off = (m_pad * k + 255) & !255;
        let meta_bytes = m_pad * (k / 64) * 4;
        let qs_off = (sx_off + meta_bytes + 255) & !255;
        let raw = sc_fused.raw_bytes();
        let sx_vals: &[f32] = bytemuck::cast_slice(&raw[sx_off..sx_off + meta_bytes]);
        let qs_vals: &[f32] = bytemuck::cast_slice(&raw[qs_off..qs_off + meta_bytes]);
        let k64 = k / 64;
        for row in 0..m.min(18) {
            let m_blk = row / 16;
            let row_local = row % 16;
            for g64 in 0..k64.min(16) {
                let mut amax = 0.0f32;
                let mut vals = [0.0f32; 64];
                for (j, slot) in vals.iter_mut().enumerate() {
                    let b =
                        half::bf16::from_f32(cpu_out[row * k + g64 * 64 + j]).to_f32();
                    *slot = b;
                    amax = amax.max(b.abs());
                }
                let (exp_sx, exp_inv) =
                    if amax > f32::from_bits(0x0d80_0000) && amax.is_finite() {
                        (amax / 127.0, 127.0 / amax)
                    } else {
                        (0.0, 0.0)
                    };
                let exp_qsum: i32 = vals
                    .iter()
                    .map(|&v| {
                        (v * exp_inv).clamp(-127.0, 127.0).round_ties_even() as i32
                    })
                    .sum();
                let idx = (m_blk * k64 + g64) * 16 + row_local;
                let rel = (sx_vals[idx] - exp_sx).abs() / exp_sx.abs().max(1e-6);
                assert!(
                    rel <= 2e-2,
                    "g64 sx mismatch m={m} row={row} g64={g64}: gpu={} cpu={exp_sx}",
                    sx_vals[idx]
                );
                assert!(
                    (qs_vals[idx] - exp_qsum as f32).abs() <= 6.0,
                    "g64 qs mismatch m={m} row={row} g64={g64}: gpu={} cpu={exp_qsum}",
                    qs_vals[idx]
                );
            }
        }
    }

    // Edge cases: all-zero row (amax <= 2^-100 -> 0) and Inf/NaN rows (-> qNaN).
    let (m, h) = (4usize, 2usize);
    let k = h * dim;
    let mut x_edge = vec![0.0f32; m * k];
    let g_edge = vec![1.0f32; m * k];
    let w_edge = vec![1.0f32; dim];
    x_edge[k..2 * k].fill(0.5);
    x_edge[2 * k] = f32::INFINITY;
    x_edge[3 * k + 70] = f32::NAN;
    let tx = Tensor::from_f32_as_bf16(&ctx, &x_edge, &[m, k]).unwrap();
    let tg = Tensor::from_f32_as_bf16(&ctx, &g_edge, &[m, k]).unwrap();
    let tw = Tensor::from_f32(&ctx, &w_edge, &[dim]).unwrap();
    let need_bytes = i8_b_qs_g64_scratch_bytes(m, k).unwrap();
    let sc = Tensor::zeros(&ctx, &[need_bytes.div_ceil(4)], DType::U32).unwrap();
    let pass = ctx.begin().unwrap();
    gated_rmsnorm_to_i8_g64_b_qs(
        &ctx,
        &pass,
        &tx,
        &tg,
        &tw,
        &sc,
        m,
        h,
        eps,
        GdnGate::Sigmoid,
    )
    .unwrap();
    pass.commit_wait().unwrap();

    let m_pad = 16usize;
    let sx_off = (m_pad * k + 255) & !255;
    let meta_bytes = m_pad * (k / 64) * 4;
    let qs_off = (sx_off + meta_bytes + 255) & !255;
    let raw = sc.raw_bytes();
    let sx_u32: &[u32] = bytemuck::cast_slice(&raw[sx_off..sx_off + meta_bytes]);
    let qs_u32: &[u32] = bytemuck::cast_slice(&raw[qs_off..qs_off + meta_bytes]);
    assert_eq!(sx_u32[0], 0u32);
    assert_eq!(qs_u32[0], 0u32);
    assert_eq!(sx_u32[2], 0x7fc0_0000u32);
    assert_eq!(qs_u32[2], 0x7fc0_0000u32);
    // Row 3: NaN at elem 70 (head 0, g64 group 1).
    assert_eq!(sx_u32[16 + 3], 0x7fc0_0000u32);
    assert_eq!(qs_u32[16 + 3], 0x7fc0_0000u32);

    // Alignment invariant and undersized scratch / zero-m guards.
    let sc_big =
        Tensor::zeros(&ctx, &[need_bytes.div_ceil(2) + 8], DType::BF16).unwrap();
    assert!(sc_big.view(1, &[need_bytes.div_ceil(2)]).is_err());
    let sc_small = Tensor::zeros(&ctx, &[16], DType::U32).unwrap();
    let pass = ctx.begin().unwrap();
    assert!(
        gated_rmsnorm_to_i8_g64_b_qs(
            &ctx,
            &pass,
            &tx,
            &tg,
            &tw,
            &sc_small,
            m,
            h,
            eps,
            GdnGate::Sigmoid,
        )
        .is_err()
    );
    assert!(
        gated_rmsnorm_to_i8_g64_b_qs(
            &ctx,
            &pass,
            &tx,
            &tg,
            &tw,
            &sc,
            0,
            h,
            eps,
            GdnGate::Sigmoid,
        )
        .is_err()
    );
    drop(pass);
}

/// Interleaved ABBA micro-kernel timing probe comparing unfused
/// (`gated_rmsnorm` + barrier + `i8_quant_bf16_to_g32_b_qs`) vs fused
/// (`gated_rmsnorm_to_i8_g32_b_qs`) across 36 GDN layers (`H = 32, K = 4096`).
#[cfg(target_os = "linux")]
#[test]
#[ignore = "timing only"]
fn gdn_fused_i8_prep_timing() {
    use crate::kernels::quant::{i8_b_qs_scratch_bytes, quant_bf16_to_i8_g32_b_qs};
    use std::time::Instant;

    let ctx = MetalContext::new().expect("metal context");
    if !ctx.matrix16_int8() {
        return;
    }
    let (h, dim, layers) = (32usize, GDN_HEAD_DIM, 36usize);
    let k = h * dim;
    let eps = 1e-6f32;
    let mut rng = StdRng::seed_from_u64(5150);

    for m in [128usize, 512, 1024] {
        let x_f32: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
        let g_f32: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
        let w_f32: Vec<f32> = (0..dim).map(|_| rng.gen_range(0.5f32..1.5)).collect();
        let tx = Tensor::from_f32_as_bf16(&ctx, &x_f32, &[m, k]).unwrap();
        let tg = Tensor::from_f32_as_bf16(&ctx, &g_f32, &[m, k]).unwrap();
        let tw = Tensor::from_f32(&ctx, &w_f32, &[dim]).unwrap();
        let mid = Tensor::zeros(&ctx, &[m, k], DType::BF16).unwrap();
        let need = i8_b_qs_scratch_bytes(m, k).unwrap();
        let sc = Tensor::zeros(&ctx, &[need.div_ceil(4)], DType::U32).unwrap();

        let run_one = |fused: bool| -> f64 {
            let t0 = Instant::now();
            let pass = ctx.begin().unwrap();
            for _ in 0..layers {
                if fused {
                    gated_rmsnorm_to_i8_g32_b_qs(
                        &ctx,
                        &pass,
                        &tx,
                        &tg,
                        &tw,
                        &sc,
                        m,
                        h,
                        eps,
                        GdnGate::Sigmoid,
                    )
                    .unwrap();
                    pass.level_barrier(&[&sc]).unwrap();
                } else {
                    gated_rmsnorm(
                        &ctx,
                        &pass,
                        &tx,
                        &tg,
                        &tw,
                        &mid,
                        eps,
                        GdnGate::Sigmoid,
                    )
                    .unwrap();
                    pass.level_barrier(&[&mid]).unwrap();
                    quant_bf16_to_i8_g32_b_qs(&ctx, &pass, &mid, &sc).unwrap();
                    pass.level_barrier(&[&sc]).unwrap();
                }
            }
            pass.commit_wait().unwrap();
            t0.elapsed().as_secs_f64() * 1e3
        };

        for _ in 0..3 {
            let _ = run_one(false);
            let _ = run_one(true);
        }
        let mut unf = Vec::new();
        let mut fus = Vec::new();
        for _ in 0..7 {
            unf.push(run_one(false));
            fus.push(run_one(true));
            fus.push(run_one(true));
            unf.push(run_one(false));
        }
        unf.sort_by(f64::total_cmp);
        fus.sort_by(f64::total_cmp);
        let mu = unf[unf.len() / 2];
        let mf = fus[fus.len() / 2];
        eprintln!(
            "GDN i8 prep M={m:4} (36L, K={k}): unfused={mu:6.3} ms  fused={mf:6.3} ms  speedup={:.2}x",
            mu / mf
        );
    }
}
