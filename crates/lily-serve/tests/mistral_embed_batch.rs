//! Unit and integration tests for Mistral Embed cross-request coalescing.
//!
//! Exercises [`lily_serve::mistral_embed_serve::run_worker_loop`] against a
//! deterministic CPU [`EmbedBackend`] so zero-wait lone-request behavior,
//! multi-request coalescing, independent token/patch/frame/item caps, strict
//! FIFO admission, mixed Matryoshka dimensions/normalization/encoding formats,
//! per-job error isolation, cancellation skipping, and exact parity run without
//! requiring GPU hardware.

use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Result, bail, ensure};
use lily::mistral_embed::preprocess::{PreprocessedImage, PreprocessedVideo};
use lily_serve::api::EmbeddingFormat;
use lily_serve::data_uri::decode_base64;
use lily_serve::mistral_embed_serve::{
    BatchCaps, EmbedBackend, EmbedJob, EmbedReply, PreparedItem, default_batch_caps,
    format_embed_response, reply_channel, run_worker_loop,
};

const DIM: usize = 16;
const MERGE: usize = 2;
const VOCAB: usize = 1000;
const EOS: u32 = 2;

#[derive(Clone, Debug, PartialEq, Eq)]
enum CallRecord {
    Text { seqs: Vec<Vec<u32>>, gpu_norm: bool },
    Images { patch_counts: Vec<usize>, gpu_norm: bool },
    Videos { frame_counts: Vec<usize>, gpu_norm: bool },
}

struct MockBackend {
    calls: Mutex<Vec<CallRecord>>,
    delay: Duration,
    fail_text: Option<String>,
    drop_last_text: bool,
    drop_last_image: bool,
    on_first_text_call: Option<(mpsc::SyncSender<()>, Mutex<mpsc::Receiver<()>>)>,
}

impl MockBackend {
    fn new() -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            delay: Duration::ZERO,
            fail_text: None,
            drop_last_text: false,
            drop_last_image: false,
            on_first_text_call: None,
        }
    }

    fn with_delay(delay: Duration) -> Self {
        Self { delay, ..Self::new() }
    }

    fn calls(&self) -> Vec<CallRecord> {
        self.calls.lock().expect("lock").clone()
    }
}

fn deterministic_raw_vec(seed: u64) -> Vec<f32> {
    (0..DIM)
        .map(|d| {
            let x = seed.wrapping_mul(6364136223846793005).wrapping_add(d as u64 + 1);
            let frac = ((x >> 33) as f32) / ((1u64 << 31) as f32);
            (frac * 2.0 - 1.0) * 3.0 + 0.1 * (d as f32 + 1.0)
        })
        .collect()
}

fn l2_norm(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-12);
    let inv = 1.0 / norm;
    for x in &mut v {
        *x *= inv;
    }
    v
}

fn token_seq_raw_embedding(seq: &[u32]) -> Vec<f32> {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ (seq.len() as u64);
    for &t in seq {
        seed = seed.rotate_left(7) ^ (u64::from(t) + 0x517c_c1b7_2722_0a95);
    }
    deterministic_raw_vec(seed)
}

fn image_raw_embedding(img: &PreprocessedImage) -> Vec<f32> {
    let first = img.patches_bf16.first().copied().unwrap_or(0);
    let seed = ((img.grid_h as u64) << 32)
        ^ ((img.grid_w as u64) << 16)
        ^ u64::from(first)
        ^ 0x1234_5678;
    deterministic_raw_vec(seed)
}

fn video_raw_embedding(vid: &PreprocessedVideo) -> Vec<f32> {
    let first =
        vid.frames.first().and_then(|f| f.patches_bf16.first().copied()).unwrap_or(0);
    let seed = ((vid.frames.len() as u64) << 40)
        ^ ((vid.grid_h as u64) << 24)
        ^ ((vid.grid_w as u64) << 16)
        ^ u64::from(first)
        ^ 0xface_b00c;
    deterministic_raw_vec(seed)
}

impl EmbedBackend for MockBackend {
    fn projection_dim(&self) -> usize {
        DIM
    }

    fn spatial_merge_size(&self) -> usize {
        MERGE
    }

    fn text_vocab_size(&self) -> usize {
        VOCAB
    }

    fn eos_token_id(&self) -> u32 {
        EOS
    }

    fn encode_text(&self, text: &str) -> Result<Vec<u32>> {
        if text.starts_with("BAD_TEXT") {
            bail!("simulated tokenizer failure for {text:?}");
        }
        // Deterministically map whitespace-separated words to token IDs in 10..900,
        // bracketed by BOS=1 and EOS=2.
        let mut ids = vec![1u32];
        for word in text.split_whitespace() {
            let mut h = 0u32;
            for b in word.bytes() {
                h = h.wrapping_mul(31).wrapping_add(u32::from(b));
            }
            ids.push(10 + (h % 890));
        }
        ids.push(EOS);
        Ok(ids)
    }

    fn normalize_token_ids(&self, mut ids: Vec<u32>) -> Result<Vec<u32>> {
        ensure!(!ids.is_empty(), "empty token id sequence");
        for &id in &ids {
            ensure!(
                (id as usize) < VOCAB,
                "token id {id} out of range (vocab_size {VOCAB})"
            );
        }
        if !ids.contains(&EOS) {
            ids.push(EOS);
        }
        Ok(ids)
    }

    fn embed_token_batches(
        &self,
        seqs: &[&[u32]],
        normalize: bool,
    ) -> Result<Vec<Vec<f32>>> {
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        let call_idx = {
            let mut calls = self.calls.lock().expect("lock");
            let idx = calls.len();
            calls.push(CallRecord::Text {
                seqs: seqs.iter().map(|s| s.to_vec()).collect(),
                gpu_norm: normalize,
            });
            idx
        };
        if call_idx == 0
            && let Some((entered_tx, release_rx)) = &self.on_first_text_call
        {
            let _ = entered_tx.send(());
            let _ = release_rx.lock().expect("lock").recv();
        }
        if let Some(msg) = &self.fail_text {
            bail!("{msg}");
        }
        let mut out: Vec<Vec<f32>> = seqs
            .iter()
            .map(|s| {
                let raw = token_seq_raw_embedding(s);
                if normalize { l2_norm(raw) } else { raw }
            })
            .collect();
        if self.drop_last_text && !out.is_empty() {
            out.pop();
        }
        Ok(out)
    }

    fn embed_images(
        &self,
        images: &[PreprocessedImage],
        normalize: bool,
    ) -> Result<Vec<Vec<f32>>> {
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        self.calls.lock().expect("lock").push(CallRecord::Images {
            patch_counts: images.iter().map(PreprocessedImage::num_patches).collect(),
            gpu_norm: normalize,
        });
        let mut out: Vec<Vec<f32>> = images
            .iter()
            .map(|img| {
                let raw = image_raw_embedding(img);
                if normalize { l2_norm(raw) } else { raw }
            })
            .collect();
        if self.drop_last_image && !out.is_empty() {
            out.pop();
        }
        Ok(out)
    }

    fn embed_videos(
        &self,
        videos: &[PreprocessedVideo],
        normalize: bool,
    ) -> Result<Vec<Vec<f32>>> {
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        self.calls.lock().expect("lock").push(CallRecord::Videos {
            frame_counts: videos.iter().map(|v| v.frames.len()).collect(),
            gpu_norm: normalize,
        });
        Ok(videos
            .iter()
            .map(|vid| {
                let raw = video_raw_embedding(vid);
                if normalize { l2_norm(raw) } else { raw }
            })
            .collect())
    }
}

fn fake_image(grid_h: usize, grid_w: usize, tag: u16) -> PreprocessedImage {
    let n = grid_h * grid_w;
    PreprocessedImage {
        patches_bf16: vec![tag; n.max(1)],
        grid_h,
        grid_w,
        resized_hw: (grid_h * 14, grid_w * 14),
        row_width: 1,
    }
}

fn fake_video(
    num_frames: usize,
    grid_h: usize,
    grid_w: usize,
    tag: u16,
) -> PreprocessedVideo {
    let frames =
        (0..num_frames).map(|i| fake_image(grid_h, grid_w, tag + i as u16)).collect();
    PreprocessedVideo { frames, grid_h, grid_w }
}

fn make_job(
    items: Vec<PreparedItem>,
    normalize: bool,
    dimensions: usize,
) -> (EmbedJob, lily_serve::mistral_embed_serve::ReplyRx<Result<EmbedReply>>) {
    let (reply, rx) = reply_channel();
    (EmbedJob { items, normalize, dimensions, reply }, rx)
}

fn assert_vecs_close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len(), "vector length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            (x - y).abs() <= tol,
            "mismatch at dim {i}: {x} vs {y} (diff {})",
            (x - y).abs()
        );
    }
}

#[test]
fn single_request_zero_wait_fast_path() {
    let backend = Arc::new(MockBackend::new());
    let caps = default_batch_caps(true);
    let (tx, rx) = mpsc::sync_channel(16);
    let b = Arc::clone(&backend);
    let handle = std::thread::spawn(move || run_worker_loop(b.as_ref(), rx, caps));

    let (job, reply_rx) =
        make_job(vec![PreparedItem::Text("hello world".into())], true, DIM);
    let t0 = Instant::now();
    tx.send(job).expect("send");
    let reply = reply_rx.recv().expect("recv").expect("ok");
    let elapsed = t0.elapsed();

    drop(tx);
    handle.join().expect("join");

    assert!(
        elapsed < Duration::from_millis(50),
        "single lone request waited unexpectedly: {elapsed:?}"
    );
    assert_eq!(reply.embeddings.len(), 1);
    assert_eq!(reply.prompt_tokens, 4); // BOS + 2 words + EOS
    assert_eq!(backend.calls().len(), 1);
    match &backend.calls()[0] {
        CallRecord::Text { seqs, gpu_norm } => {
            assert_eq!(seqs.len(), 1);
            assert!(
                *gpu_norm,
                "default full-dim normalized request should use gpu_norm"
            );
        }
        other => panic!("unexpected backend call: {other:?}"),
    }
}

#[test]
fn multi_request_text_coalescing_and_exact_parity() {
    let caps = default_batch_caps(false);

    // Pre-fill channel with 8 mixed-length requests before starting worker so
    // all 8 are immediately available to the first drain.
    let inputs: Vec<Vec<PreparedItem>> = vec![
        vec![PreparedItem::Text("short".into())],
        vec![PreparedItem::Text("a somewhat longer prompt with several words".into())],
        vec![PreparedItem::Tokens(vec![10, 20, 30])],
        vec![PreparedItem::NormalizedTokens(vec![1, 42, 43, 44, EOS])],
        vec![
            PreparedItem::Text("item zero".into()),
            PreparedItem::Text("item one with more words here".into()),
        ],
        vec![PreparedItem::Tokens(vec![1, 99, EOS])],
        vec![PreparedItem::Text("alpha beta gamma delta epsilon zeta".into())],
        vec![PreparedItem::NormalizedTokens(vec![1, 7, EOS])],
    ];

    // Reference: run each request strictly alone (C=1).
    let ref_backend = MockBackend::new();
    let mut expected: Vec<(Vec<Vec<f32>>, usize)> = Vec::new();
    for req_items in &inputs {
        let cloned: Vec<PreparedItem> = req_items
            .iter()
            .map(|it| match it {
                PreparedItem::Text(s) => PreparedItem::Text(s.clone()),
                PreparedItem::Tokens(v) => PreparedItem::Tokens(v.clone()),
                PreparedItem::NormalizedTokens(v) => {
                    PreparedItem::NormalizedTokens(v.clone())
                }
                _ => unreachable!(),
            })
            .collect();
        let (tx, rx) = mpsc::sync_channel(4);
        let (job, rrx) = make_job(cloned, true, DIM);
        tx.send(job).expect("send");
        drop(tx);
        run_worker_loop(&ref_backend, rx, caps);
        let rep = rrx.recv().expect("recv").expect("ok");
        expected.push((rep.embeddings, rep.prompt_tokens));
    }

    // Coalesced run: enqueue all 8 requests at once.
    let backend = MockBackend::new();
    let (tx, rx) = mpsc::sync_channel(16);
    let mut receivers = Vec::new();
    for req_items in inputs {
        let (job, rrx) = make_job(req_items, true, DIM);
        tx.send(job).expect("send");
        receivers.push(rrx);
    }
    drop(tx);
    run_worker_loop(&backend, rx, caps);

    // All 8 requests (9 total items) must pack into ONE single GPU text pass.
    assert_eq!(backend.calls().len(), 1);
    match &backend.calls()[0] {
        CallRecord::Text { seqs, gpu_norm } => {
            assert_eq!(seqs.len(), 9);
            assert!(*gpu_norm);
        }
        other => panic!("unexpected call: {other:?}"),
    }

    for (idx, (rrx, (exp_embs, exp_toks))) in
        receivers.into_iter().zip(expected).enumerate()
    {
        let rep = rrx.recv().expect("recv").expect("ok");
        assert_eq!(rep.prompt_tokens, exp_toks, "usage mismatch for job {idx}");
        assert_eq!(rep.embeddings.len(), exp_embs.len(), "slice len mismatch {idx}");
        for (a, b) in rep.embeddings.iter().zip(exp_embs.iter()) {
            assert_eq!(a, b, "exact embedding parity mismatch for job {idx}");
        }
    }
}

#[test]
fn strict_fifo_ordering_under_token_and_item_caps() {
    // Token cap = 10. Queue: A (6 tokens), B (6 tokens), C (3 tokens).
    // Even though A+C = 9 <= 10, B MUST NOT be bypassed: batches must be [A], then [B, C].
    let caps = BatchCaps {
        max_items: 16,
        max_tokens: 10,
        max_image_patches: 64,
        max_video_frames: 16,
    };
    let backend = MockBackend::new();
    let (tx, rx) = mpsc::sync_channel(8);

    let seq_a = vec![1, 10, 11, 12, 13, EOS]; // 6 tokens
    let seq_b = vec![1, 20, 21, 22, 23, EOS]; // 6 tokens
    let seq_c = vec![1, 30, EOS]; // 3 tokens

    let (ja, ra) =
        make_job(vec![PreparedItem::NormalizedTokens(seq_a.clone())], true, DIM);
    let (jb, rb) =
        make_job(vec![PreparedItem::NormalizedTokens(seq_b.clone())], true, DIM);
    let (jc, rc) =
        make_job(vec![PreparedItem::NormalizedTokens(seq_c.clone())], true, DIM);
    tx.send(ja).expect("send a");
    tx.send(jb).expect("send b");
    tx.send(jc).expect("send c");
    drop(tx);

    run_worker_loop(&backend, rx, caps);

    let calls = backend.calls();
    assert_eq!(calls.len(), 2, "expected 2 batches: [A], [B, C]");
    assert_eq!(
        calls[0],
        CallRecord::Text { seqs: vec![seq_a.clone()], gpu_norm: true }
    );
    assert_eq!(
        calls[1],
        CallRecord::Text { seqs: vec![seq_b.clone(), seq_c.clone()], gpu_norm: true }
    );

    assert_eq!(ra.recv().expect("a").expect("ok").prompt_tokens, 6);
    assert_eq!(rb.recv().expect("b").expect("ok").prompt_tokens, 6);
    assert_eq!(rc.recv().expect("c").expect("ok").prompt_tokens, 3);

    // Item cap = 3. Queue: A (2 items), B (2 items), C (1 item).
    // Must execute strictly as [A], then [B, C].
    let item_caps = BatchCaps {
        max_items: 3,
        max_tokens: 1000,
        max_image_patches: 1000,
        max_video_frames: 100,
    };
    let backend2 = MockBackend::new();
    let (tx2, rx2) = mpsc::sync_channel(8);
    let (j1, r1) = make_job(
        vec![
            PreparedItem::NormalizedTokens(vec![1, 10, EOS]),
            PreparedItem::NormalizedTokens(vec![1, 11, EOS]),
        ],
        true,
        DIM,
    );
    let (j2, r2) = make_job(
        vec![
            PreparedItem::NormalizedTokens(vec![1, 20, EOS]),
            PreparedItem::NormalizedTokens(vec![1, 21, EOS]),
        ],
        true,
        DIM,
    );
    let (j3, r3) =
        make_job(vec![PreparedItem::NormalizedTokens(vec![1, 30, EOS])], true, DIM);
    tx2.send(j1).expect("send 1");
    tx2.send(j2).expect("send 2");
    tx2.send(j3).expect("send 3");
    drop(tx2);

    run_worker_loop(&backend2, rx2, item_caps);
    let calls2 = backend2.calls();
    assert_eq!(calls2.len(), 2);
    match (&calls2[0], &calls2[1]) {
        (CallRecord::Text { seqs: s0, .. }, CallRecord::Text { seqs: s1, .. }) => {
            assert_eq!(s0.len(), 2);
            assert_eq!(s1.len(), 3);
        }
        other => panic!("unexpected calls: {other:?}"),
    }
    assert_eq!(r1.recv().expect("1").expect("ok").embeddings.len(), 2);
    assert_eq!(r2.recv().expect("2").expect("ok").embeddings.len(), 2);
    assert_eq!(r3.recv().expect("3").expect("ok").embeddings.len(), 1);
}

#[test]
fn multimodal_image_patch_cap_and_video_frame_cap_splitting() {
    // Image patch cap = 24. Queue: 16 patches (4x4), 8 patches (2x4), 16 patches (4x4).
    // Must split into [16, 8] (24 <= 24) and [16].
    let caps = BatchCaps {
        max_items: 16,
        max_tokens: 256,
        max_image_patches: 24,
        max_video_frames: 6,
    };
    let backend = MockBackend::new();
    let (tx, rx) = mpsc::sync_channel(16);

    let img0 = fake_image(4, 4, 1); // 16 patches -> 4 merged tokens
    let img1 = fake_image(2, 4, 2); // 8 patches  -> 2 merged tokens
    let img2 = fake_image(4, 4, 3); // 16 patches -> 4 merged tokens

    let (ji0, ri0) = make_job(vec![PreparedItem::Image(img0.clone())], true, DIM);
    let (ji1, ri1) = make_job(vec![PreparedItem::Image(img1.clone())], true, DIM);
    let (ji2, ri2) = make_job(vec![PreparedItem::Image(img2.clone())], true, DIM);

    // Followed by 3 videos: 4 frames, 2 frames, 4 frames with max_video_frames = 6.
    // Lane switch (Image -> Video) preserves strict FIFO, then videos split [4, 2] and [4].
    let vid0 = fake_video(4, 2, 2, 10); // 4 frames * 1 merged token = 4 tokens
    let vid1 = fake_video(2, 2, 2, 20); // 2 frames * 1 merged token = 2 tokens
    let vid2 = fake_video(4, 2, 2, 30); // 4 frames * 1 merged token = 4 tokens

    let (jv0, rv0) = make_job(vec![PreparedItem::Video(vid0.clone())], true, DIM);
    let (jv1, rv1) = make_job(vec![PreparedItem::Video(vid1.clone())], true, DIM);
    let (jv2, rv2) = make_job(vec![PreparedItem::Video(vid2.clone())], true, DIM);

    for job in [ji0, ji1, ji2, jv0, jv1, jv2] {
        tx.send(job).expect("send");
    }
    drop(tx);

    run_worker_loop(&backend, rx, caps);

    let calls = backend.calls();
    assert_eq!(
        calls,
        vec![
            CallRecord::Images { patch_counts: vec![16, 8], gpu_norm: true },
            CallRecord::Images { patch_counts: vec![16], gpu_norm: true },
            CallRecord::Videos { frame_counts: vec![4, 2], gpu_norm: true },
            CallRecord::Videos { frame_counts: vec![4], gpu_norm: true },
        ]
    );

    let r0 = ri0.recv().expect("i0").expect("ok");
    let r1 = ri1.recv().expect("i1").expect("ok");
    let r2 = ri2.recv().expect("i2").expect("ok");
    assert_eq!(r0.prompt_tokens, 4);
    assert_eq!(r1.prompt_tokens, 2);
    assert_eq!(r2.prompt_tokens, 4);
    assert_eq!(r0.embeddings[0], l2_norm(image_raw_embedding(&img0)));
    assert_eq!(r1.embeddings[0], l2_norm(image_raw_embedding(&img1)));
    assert_eq!(r2.embeddings[0], l2_norm(image_raw_embedding(&img2)));

    let vr0 = rv0.recv().expect("v0").expect("ok");
    let vr1 = rv1.recv().expect("v1").expect("ok");
    let vr2 = rv2.recv().expect("v2").expect("ok");
    assert_eq!(vr0.prompt_tokens, 4);
    assert_eq!(vr1.prompt_tokens, 2);
    assert_eq!(vr2.prompt_tokens, 4);
    assert_eq!(vr0.embeddings[0], l2_norm(video_raw_embedding(&vid0)));
    assert_eq!(vr1.embeddings[0], l2_norm(video_raw_embedding(&vid1)));
    assert_eq!(vr2.embeddings[0], l2_norm(video_raw_embedding(&vid2)));
}

#[test]
fn modality_lanes_preserve_fifo_and_pack_mixed_text_image_requests() {
    let caps = default_batch_caps(true);
    let backend = MockBackend::new();
    let (tx, rx) = mpsc::sync_channel(16);

    let img_a = fake_image(2, 2, 5);
    let img_b = fake_image(2, 2, 6);

    // Queue: [TextOnly, Mixed(Text+Image), Mixed(Image+Text), TextOnly, TextOnly]
    // Expected batches:
    //   1. [TextOnly] (never waits for images)
    //   2. [Mixed1, Mixed2] (Image lane: 1 text pass of 2 seqs + 1 image pass of 2 imgs)
    //   3. [TextOnly, TextOnly] (coalesced in TextOnly lane)
    let (j0, r0) =
        make_job(vec![PreparedItem::Text("lone fast text".into())], true, DIM);
    let (j1, r1) = make_job(
        vec![
            PreparedItem::Text("caption one".into()),
            PreparedItem::Image(img_a.clone()),
        ],
        true,
        DIM,
    );
    let (j2, r2) = make_job(
        vec![
            PreparedItem::Image(img_b.clone()),
            PreparedItem::Text("caption two words".into()),
        ],
        true,
        DIM,
    );
    let (j3, r3) = make_job(vec![PreparedItem::Text("tail one".into())], true, DIM);
    let (j4, r4) = make_job(vec![PreparedItem::Text("tail two".into())], true, DIM);

    for job in [j0, j1, j2, j3, j4] {
        tx.send(job).expect("send");
    }
    drop(tx);

    run_worker_loop(&backend, rx, caps);

    let calls = backend.calls();
    assert_eq!(calls.len(), 4);
    assert!(matches!(&calls[0], CallRecord::Text { seqs, .. } if seqs.len() == 1));
    assert!(matches!(&calls[1], CallRecord::Text { seqs, .. } if seqs.len() == 2));
    assert!(
        matches!(&calls[2], CallRecord::Images { patch_counts, .. } if patch_counts.len() == 2)
    );
    assert!(matches!(&calls[3], CallRecord::Text { seqs, .. } if seqs.len() == 2));

    let rep0 = r0.recv().expect("0").expect("ok");
    let rep1 = r1.recv().expect("1").expect("ok");
    let rep2 = r2.recv().expect("2").expect("ok");
    let rep3 = r3.recv().expect("3").expect("ok");
    let rep4 = r4.recv().expect("4").expect("ok");

    // Verify exact per-item ordering within each mixed multimodal request.
    assert_eq!(rep0.embeddings.len(), 1);
    assert_eq!(rep1.embeddings.len(), 2);
    assert_eq!(rep1.embeddings[1], l2_norm(image_raw_embedding(&img_a)));
    assert_eq!(rep1.prompt_tokens, 4 + 1); // 4 text tokens + 1 merged image token
    assert_eq!(rep2.embeddings.len(), 2);
    assert_eq!(rep2.embeddings[0], l2_norm(image_raw_embedding(&img_b)));
    assert_eq!(rep2.prompt_tokens, 1 + 5); // 1 merged image token + 5 text tokens
    assert_eq!(rep3.embeddings.len(), 1);
    assert_eq!(rep4.embeddings.len(), 1);
}

#[test]
fn mixed_dimensions_normalize_and_encoding_formats_in_one_super_batch() {
    let caps = default_batch_caps(true);
    let backend = MockBackend::new();
    let (tx, rx) = mpsc::sync_channel(16);

    let s0 = vec![1, 100, 101, EOS];
    let s1 = vec![1, 200, 201, 202, EOS];
    let s2 = vec![1, 300, EOS];
    let s3 = vec![1, 400, 401, 402, 403, EOS];

    let (j0, r0) =
        make_job(vec![PreparedItem::NormalizedTokens(s0.clone())], true, DIM);
    let (j1, r1) = make_job(vec![PreparedItem::NormalizedTokens(s1.clone())], true, 8);
    let (j2, r2) =
        make_job(vec![PreparedItem::NormalizedTokens(s2.clone())], false, DIM);
    let (j3, r3) = make_job(vec![PreparedItem::NormalizedTokens(s3.clone())], false, 6);

    for job in [j0, j1, j2, j3] {
        tx.send(job).expect("send");
    }
    drop(tx);

    run_worker_loop(&backend, rx, caps);

    // All 4 requests share ONE GPU call with gpu_norm=false so per-job
    // Matryoshka truncation and L2 normalization apply independently.
    let calls = backend.calls();
    assert_eq!(calls.len(), 1);
    match &calls[0] {
        CallRecord::Text { seqs, gpu_norm } => {
            assert_eq!(seqs.len(), 4);
            assert!(!*gpu_norm, "mixed dim/normalize batch must fetch raw projections");
        }
        other => panic!("unexpected call: {other:?}"),
    }

    let rep0 = r0.recv().expect("0").expect("ok");
    let rep1 = r1.recv().expect("1").expect("ok");
    let rep2 = r2.recv().expect("2").expect("ok");
    let rep3 = r3.recv().expect("3").expect("ok");

    assert_eq!(rep0.prompt_tokens, s0.len());
    assert_eq!(rep1.prompt_tokens, s1.len());
    assert_eq!(rep2.prompt_tokens, s2.len());
    assert_eq!(rep3.prompt_tokens, s3.len());

    let exp0 = l2_norm(token_seq_raw_embedding(&s0));
    let mut exp1 = token_seq_raw_embedding(&s1);
    exp1.truncate(8);
    let exp1 = l2_norm(exp1);
    let exp2 = token_seq_raw_embedding(&s2);
    let mut exp3 = token_seq_raw_embedding(&s3);
    exp3.truncate(6);

    assert_vecs_close(&rep0.embeddings[0], &exp0, 1e-6);
    assert_vecs_close(&rep1.embeddings[0], &exp1, 1e-6);
    assert_vecs_close(&rep2.embeddings[0], &exp2, 1e-6);
    assert_vecs_close(&rep3.embeddings[0], &exp3, 1e-6);

    // Verify per-request encoding_format serialization (float vs base64).
    let json_float = format_embed_response("test-model", rep0, EmbeddingFormat::Float);
    let json_b64 = format_embed_response("test-model", rep1, EmbeddingFormat::Base64);
    assert_eq!(json_float["usage"]["prompt_tokens"], s0.len());
    assert_eq!(json_float["data"][0]["embedding"].as_array().expect("arr").len(), DIM);

    assert_eq!(json_b64["usage"]["prompt_tokens"], s1.len());
    let b64_str = json_b64["data"][0]["embedding"].as_str().expect("base64 str");
    let decoded_bytes = decode_base64(b64_str).expect("decode base64");
    let decoded_f32: &[f32] = bytemuck::cast_slice(&decoded_bytes);
    assert_vecs_close(decoded_f32, &exp1, 1e-6);
}

#[test]
fn per_job_preprocessing_error_isolation() {
    let caps = default_batch_caps(true);
    let backend = MockBackend::new();
    let (tx, rx) = mpsc::sync_channel(16);

    let (j_ok1, r_ok1) =
        make_job(vec![PreparedItem::Text("good first".into())], true, DIM);
    let (j_bad_tok, r_bad_tok) =
        make_job(vec![PreparedItem::Text("BAD_TEXT boom".into())], true, DIM);
    let (j_bad_oov, r_bad_oov) =
        make_job(vec![PreparedItem::Tokens(vec![1, 999_999, EOS])], true, DIM);
    let (j_bad_no_eos, r_bad_no_eos) =
        make_job(vec![PreparedItem::NormalizedTokens(vec![1, 42, 43])], true, DIM);
    let (j_bad_img, r_bad_img) = make_job(
        vec![PreparedItem::Image(PreprocessedImage {
            patches_bf16: vec![],
            grid_h: 0,
            grid_w: 0,
            resized_hw: (0, 0),
            row_width: 1,
        })],
        true,
        DIM,
    );
    let (j_bad_img_buf, r_bad_img_buf) = make_job(
        vec![PreparedItem::Image(PreprocessedImage {
            patches_bf16: vec![1, 2], // 2 elements != 2*2*1 = 4
            grid_h: 2,
            grid_w: 2,
            resized_hw: (28, 28),
            row_width: 1,
        })],
        true,
        DIM,
    );
    let (j_bad_vid, r_bad_vid) = make_job(
        vec![PreparedItem::Video(PreprocessedVideo {
            frames: vec![],
            grid_h: 2,
            grid_w: 2,
        })],
        true,
        DIM,
    );
    let (j_bad_dim, r_bad_dim) =
        make_job(vec![PreparedItem::Text("dim zero".into())], true, 0);
    let (j_ok2, r_ok2) =
        make_job(vec![PreparedItem::Text("good second".into())], true, DIM);

    for job in [
        j_ok1,
        j_bad_tok,
        j_bad_oov,
        j_bad_no_eos,
        j_bad_img,
        j_bad_img_buf,
        j_bad_vid,
        j_bad_dim,
        j_ok2,
    ] {
        tx.send(job).expect("send");
    }
    drop(tx);

    run_worker_loop(&backend, rx, caps);

    // Every bad job fails independently; the two valid jobs still coalesce into
    // ONE single backend call without poisoning or splitting.
    assert_eq!(backend.calls().len(), 1);
    match &backend.calls()[0] {
        CallRecord::Text { seqs, gpu_norm } => {
            assert_eq!(seqs.len(), 2);
            assert!(*gpu_norm);
        }
        other => panic!("unexpected call: {other:?}"),
    }

    assert!(r_ok1.recv().expect("ok1").is_ok());
    assert!(r_ok2.recv().expect("ok2").is_ok());
    assert!(r_bad_tok.recv().expect("bad_tok").is_err());
    assert!(r_bad_oov.recv().expect("bad_oov").is_err());
    let no_eos_err = r_bad_no_eos.recv().expect("bad_no_eos").unwrap_err();
    assert!(
        format!("{no_eos_err:#}").contains("eos_token_id"),
        "unexpected missing-EOS error: {no_eos_err:#}"
    );
    assert!(r_bad_img.recv().expect("bad_img").is_err());
    let bad_buf_err = r_bad_img_buf.recv().expect("bad_img_buf").unwrap_err();
    assert!(
        format!("{bad_buf_err:#}").contains("buffer length"),
        "unexpected malformed image buffer error: {bad_buf_err:#}"
    );
    assert!(r_bad_vid.recv().expect("bad_vid").is_err());
    assert!(r_bad_dim.recv().expect("bad_dim").is_err());
}

#[test]
fn dropped_and_cancelled_requesters_are_skipped_before_gpu_work() {
    let caps = BatchCaps {
        max_items: 16,
        max_tokens: 6,
        max_image_patches: 64,
        max_video_frames: 16,
    };
    let backend = MockBackend::new();
    let (tx, rx) = mpsc::sync_channel(16);

    // Case 1: Mix of live and already-cancelled jobs, including one that would
    // be stashed in `pending` if it weren't cancelled.
    let (j_live1, r_live1) =
        make_job(vec![PreparedItem::NormalizedTokens(vec![1, 10, EOS])], true, DIM);
    let (j_cancel1, r_cancel1) = make_job(
        vec![PreparedItem::NormalizedTokens(vec![1, 20, 21, 22, 23, EOS])],
        true,
        DIM,
    );
    let (j_live2, r_live2) =
        make_job(vec![PreparedItem::NormalizedTokens(vec![1, 30, EOS])], true, DIM);

    drop(r_cancel1);

    tx.send(j_live1).expect("send");
    tx.send(j_cancel1).expect("send");
    tx.send(j_live2).expect("send");
    drop(tx);

    run_worker_loop(&backend, rx, caps);

    // Cancelled 6-token job was skipped before cap checks, so live1 (3 tok) +
    // live2 (3 tok) coalesced into ONE 6-token call and cancel1 never ran.
    assert_eq!(
        backend.calls(),
        vec![CallRecord::Text {
            seqs: vec![vec![1, 10, EOS], vec![1, 30, EOS]],
            gpu_norm: true,
        }]
    );
    assert!(r_live1.recv().expect("live1").is_ok());
    assert!(r_live2.recv().expect("live2").is_ok());

    // Case 2: Every queued job is cancelled -> ZERO backend calls.
    let backend_empty = MockBackend::new();
    let (tx2, rx2) = mpsc::sync_channel(8);
    let (jc_a, rc_a) =
        make_job(vec![PreparedItem::Text("dropped a".into())], true, DIM);
    let (jc_b, rc_b) =
        make_job(vec![PreparedItem::Text("dropped b".into())], true, DIM);
    drop(rc_a);
    drop(rc_b);
    tx2.send(jc_a).expect("send");
    tx2.send(jc_b).expect("send");
    drop(tx2);

    run_worker_loop(&backend_empty, rx2, caps);
    assert!(
        backend_empty.calls().is_empty(),
        "cancelled jobs must not invoke the backend"
    );
}

#[test]
fn oversized_single_request_completes_via_subchunking_without_stalling_fifo() {
    let caps = BatchCaps {
        max_items: 2,
        max_tokens: 6,
        max_image_patches: 16,
        max_video_frames: 4,
    };
    let backend = MockBackend::new();
    let (tx, rx) = mpsc::sync_channel(8);

    // Single request has 4 items (12 tokens) > max_items (2) and > max_tokens (6).
    let (j_big, r_big) = make_job(
        vec![
            PreparedItem::NormalizedTokens(vec![1, 10, EOS]),
            PreparedItem::NormalizedTokens(vec![1, 11, EOS]),
            PreparedItem::NormalizedTokens(vec![1, 12, EOS]),
            PreparedItem::NormalizedTokens(vec![1, 13, EOS]),
        ],
        true,
        DIM,
    );
    let (j_next, r_next) =
        make_job(vec![PreparedItem::NormalizedTokens(vec![1, 20, EOS])], true, DIM);
    tx.send(j_big).expect("send big");
    tx.send(j_next).expect("send next");
    drop(tx);

    run_worker_loop(&backend, rx, caps);

    // Big job is sub-chunked into [2 items] + [2 items], then j_next runs next.
    let calls = backend.calls();
    assert_eq!(calls.len(), 3);
    assert!(matches!(&calls[0], CallRecord::Text { seqs, .. } if seqs.len() == 2));
    assert!(matches!(&calls[1], CallRecord::Text { seqs, .. } if seqs.len() == 2));
    assert!(matches!(&calls[2], CallRecord::Text { seqs, .. } if seqs.len() == 1));

    let rep_big = r_big.recv().expect("big").expect("ok");
    assert_eq!(rep_big.embeddings.len(), 4);
    assert_eq!(rep_big.prompt_tokens, 12);
    let rep_next = r_next.recv().expect("next").expect("ok");
    assert_eq!(rep_next.embeddings.len(), 1);
    assert_eq!(rep_next.prompt_tokens, 3);
}

#[test]
fn concurrent_clients_coalesce_with_exact_parity() {
    let backend = Arc::new(MockBackend::with_delay(Duration::from_millis(2)));
    let caps = default_batch_caps(true);
    let (tx, rx) = mpsc::sync_channel(64);
    let worker_backend = Arc::clone(&backend);
    let worker =
        std::thread::spawn(move || run_worker_loop(worker_backend.as_ref(), rx, caps));

    let num_clients = 32usize;
    let reqs_per_client = 4usize;
    let mut handles = Vec::with_capacity(num_clients);

    for cid in 0..num_clients {
        let tx_c = tx.clone();
        handles.push(std::thread::spawn(move || {
            for r in 0..reqs_per_client {
                let seq = vec![1, 10 + (cid as u32), 200 + (r as u32), EOS];
                let expected = l2_norm(token_seq_raw_embedding(&seq));
                let (job, reply_rx) = make_job(
                    vec![PreparedItem::NormalizedTokens(seq.clone())],
                    true,
                    DIM,
                );
                tx_c.send(job).expect("send");
                let reply = reply_rx.recv().expect("recv").expect("ok");
                assert_eq!(reply.prompt_tokens, seq.len());
                assert_eq!(reply.embeddings.len(), 1);
                assert_eq!(reply.embeddings[0], expected);
            }
        }));
    }

    for h in handles {
        h.join().expect("client join");
    }
    drop(tx);
    worker.join().expect("worker join");

    let calls = backend.calls();
    let total_requests = num_clients * reqs_per_client;
    let total_seqs: usize = calls
        .iter()
        .map(|c| match c {
            CallRecord::Text { seqs, .. } => seqs.len(),
            _ => 0,
        })
        .sum();
    assert_eq!(total_seqs, total_requests);
    assert!(
        calls.len() < total_requests / 2,
        "expected strong cross-request coalescing under 32 concurrent clients, got {} calls for {total_requests} requests",
        calls.len()
    );
}

#[test]
fn pending_stashed_job_cancelled_while_first_batch_runs_is_skipped() {
    let caps = BatchCaps {
        max_items: 16,
        max_tokens: 6,
        max_image_patches: 64,
        max_video_frames: 16,
    };
    let (entered_tx, entered_rx) = mpsc::sync_channel(1);
    let (release_tx, release_rx) = mpsc::sync_channel(1);
    let backend = Arc::new(MockBackend {
        on_first_text_call: Some((entered_tx, Mutex::new(release_rx))),
        ..MockBackend::new()
    });

    // Pre-enqueue A (4 tok), B (4 tok), C (4 tok). When the worker drains batch 1,
    // A (4 tok) is admitted and B (4 tok, 4+4 > 6) is stashed in `Coalescer::pending`.
    let seq_a = vec![1, 10, 11, EOS];
    let seq_b = vec![1, 20, 21, EOS];
    let seq_c = vec![1, 30, 31, EOS];
    let (tx, rx) = mpsc::sync_channel(8);
    let (ja, ra) =
        make_job(vec![PreparedItem::NormalizedTokens(seq_a.clone())], true, DIM);
    let (jb, rb) =
        make_job(vec![PreparedItem::NormalizedTokens(seq_b.clone())], true, DIM);
    let (jc, rc) =
        make_job(vec![PreparedItem::NormalizedTokens(seq_c.clone())], true, DIM);
    tx.send(ja).expect("send a");
    tx.send(jb).expect("send b");
    tx.send(jc).expect("send c");
    drop(tx);

    let b = Arc::clone(&backend);
    let handle = std::thread::spawn(move || run_worker_loop(b.as_ref(), rx, caps));

    // Wait until batch 1 ([A]) is inside the backend, proving B is already
    // stashed in `Coalescer::pending`. Cancel B before releasing batch 1.
    entered_rx.recv().expect("batch 1 entered");
    drop(rb);
    release_tx.send(()).expect("release batch 1");

    handle.join().expect("worker join");

    // B must be dropped via `is_cancelled_prepared` without invoking the backend.
    assert_eq!(
        backend.calls(),
        vec![
            CallRecord::Text { seqs: vec![seq_a], gpu_norm: true },
            CallRecord::Text { seqs: vec![seq_c], gpu_norm: true },
        ]
    );
    assert!(ra.recv().expect("a").is_ok());
    assert!(rc.recv().expect("c").is_ok());
}

#[test]
fn single_oversized_sequence_and_multimodal_subchunking() {
    // 1. Single text sequence of 10 tokens > max_tokens (4), proving `end = start + 1`
    //    always makes forward progress, followed by a normal request in FIFO order.
    let caps = BatchCaps {
        max_items: 8,
        max_tokens: 4,
        max_image_patches: 16,
        max_video_frames: 4,
    };
    let backend = MockBackend::new();
    let (tx, rx) = mpsc::sync_channel(8);

    let long_seq = vec![1, 10, 11, 12, 13, 14, 15, 16, 17, EOS]; // 10 tokens > 4
    let short_seq = vec![1, 20, EOS]; // 3 tokens
    let (j_long, r_long) =
        make_job(vec![PreparedItem::NormalizedTokens(long_seq.clone())], true, DIM);
    let (j_short, r_short) =
        make_job(vec![PreparedItem::NormalizedTokens(short_seq.clone())], true, DIM);

    // 2. Single oversized image request: 3 images of 8 patches each (24 > max_image_patches=16)
    //    -> sub-chunks into [8, 8] and [8].
    let img0 = fake_image(2, 4, 1);
    let img1 = fake_image(2, 4, 2);
    let img2 = fake_image(2, 4, 3);
    let (j_imgs, r_imgs) = make_job(
        vec![
            PreparedItem::Image(img0.clone()),
            PreparedItem::Image(img1.clone()),
            PreparedItem::Image(img2.clone()),
        ],
        true,
        DIM,
    );

    // 3. Single oversized video request: 3 clips of 2 frames each (6 > max_video_frames=4)
    //    -> sub-chunks into [2, 2] and [2].
    let vid0 = fake_video(2, 2, 2, 10);
    let vid1 = fake_video(2, 2, 2, 20);
    let vid2 = fake_video(2, 2, 2, 30);
    let (j_vids, r_vids) = make_job(
        vec![
            PreparedItem::Video(vid0.clone()),
            PreparedItem::Video(vid1.clone()),
            PreparedItem::Video(vid2.clone()),
        ],
        true,
        DIM,
    );

    for job in [j_long, j_short, j_imgs, j_vids] {
        tx.send(job).expect("send");
    }
    drop(tx);

    run_worker_loop(&backend, rx, caps);

    assert_eq!(
        backend.calls(),
        vec![
            CallRecord::Text { seqs: vec![long_seq.clone()], gpu_norm: true },
            CallRecord::Text { seqs: vec![short_seq.clone()], gpu_norm: true },
            CallRecord::Images { patch_counts: vec![8, 8], gpu_norm: true },
            CallRecord::Images { patch_counts: vec![8], gpu_norm: true },
            CallRecord::Videos { frame_counts: vec![2, 2], gpu_norm: true },
            CallRecord::Videos { frame_counts: vec![2], gpu_norm: true },
        ]
    );

    let rep_long = r_long.recv().expect("long").expect("ok");
    assert_eq!(rep_long.prompt_tokens, 10);
    assert_eq!(rep_long.embeddings[0], l2_norm(token_seq_raw_embedding(&long_seq)));

    let rep_short = r_short.recv().expect("short").expect("ok");
    assert_eq!(rep_short.prompt_tokens, 3);
    assert_eq!(rep_short.embeddings[0], l2_norm(token_seq_raw_embedding(&short_seq)));

    let rep_imgs = r_imgs.recv().expect("imgs").expect("ok");
    assert_eq!(rep_imgs.prompt_tokens, 6); // 3 * (8 / 4)
    assert_eq!(rep_imgs.embeddings[0], l2_norm(image_raw_embedding(&img0)));
    assert_eq!(rep_imgs.embeddings[1], l2_norm(image_raw_embedding(&img1)));
    assert_eq!(rep_imgs.embeddings[2], l2_norm(image_raw_embedding(&img2)));

    let rep_vids = r_vids.recv().expect("vids").expect("ok");
    assert_eq!(rep_vids.prompt_tokens, 6); // 3 * 2 * (4 / 4)
    assert_eq!(rep_vids.embeddings[0], l2_norm(video_raw_embedding(&vid0)));
    assert_eq!(rep_vids.embeddings[1], l2_norm(video_raw_embedding(&vid1)));
    assert_eq!(rep_vids.embeddings[2], l2_norm(video_raw_embedding(&vid2)));
}

#[test]
fn mid_execution_tower_error_isolation_and_mismatched_output_count() {
    let caps = default_batch_caps(true);

    // Part A: Mixed Image-lane super-batch where job 1 has [Text, Image] and
    // job 2 has [Image] only. A text-tower failure must fail ONLY job 1 while
    // job 2 still receives its exact image embedding.
    let backend_err = MockBackend {
        fail_text: Some("simulated text tower failure".to_owned()),
        ..MockBackend::new()
    };
    let (tx, rx) = mpsc::sync_channel(8);
    let img1 = fake_image(2, 2, 11);
    let img2 = fake_image(2, 2, 22);
    let (j_mixed, r_mixed) = make_job(
        vec![
            PreparedItem::NormalizedTokens(vec![1, 50, EOS]),
            PreparedItem::Image(img1),
        ],
        true,
        DIM,
    );
    let (j_img_only, r_img_only) =
        make_job(vec![PreparedItem::Image(img2.clone())], true, DIM);
    tx.send(j_mixed).expect("send mixed");
    tx.send(j_img_only).expect("send img_only");
    drop(tx);

    run_worker_loop(&backend_err, rx, caps);

    // Both jobs coalesced into one Image-lane super-batch (2 images packed).
    assert_eq!(
        backend_err.calls(),
        vec![
            CallRecord::Text { seqs: vec![vec![1, 50, EOS]], gpu_norm: true },
            CallRecord::Images { patch_counts: vec![4, 4], gpu_norm: true },
        ]
    );
    let mixed_err = r_mixed.recv().expect("mixed").unwrap_err();
    assert!(
        format!("{mixed_err:#}").contains("simulated text tower failure"),
        "unexpected mixed job error: {mixed_err:#}"
    );
    let img_rep =
        r_img_only.recv().expect("img_only").expect("image-only job must succeed");
    assert_eq!(img_rep.prompt_tokens, 1);
    assert_eq!(img_rep.embeddings, vec![l2_norm(image_raw_embedding(&img2))]);

    // Part B: Mismatched backend output count on both direct scatter path and
    // sub-chunked path propagates clean errors without panicking.
    let backend_short_direct =
        MockBackend { drop_last_text: true, ..MockBackend::new() };
    let (tx2, rx2) = mpsc::sync_channel(8);
    let (ja, ra) =
        make_job(vec![PreparedItem::NormalizedTokens(vec![1, 10, EOS])], true, DIM);
    let (jb, rb) =
        make_job(vec![PreparedItem::NormalizedTokens(vec![1, 20, EOS])], true, DIM);
    tx2.send(ja).expect("send a");
    tx2.send(jb).expect("send b");
    drop(tx2);

    run_worker_loop(&backend_short_direct, rx2, caps);
    let err_a = ra.recv().expect("a").unwrap_err();
    let err_b = rb.recv().expect("b").unwrap_err();
    assert!(format!("{err_a:#}").contains("returned 1 embeddings for 2"));
    assert!(format!("{err_b:#}").contains("returned 1 embeddings for 2"));

    // Sub-chunked path mismatch: 3 images with max_image_patches=8 -> chunk 1
    // has 2 images (8 patches), backend drops 1 -> caught by chunk len ensure!
    let small_caps = BatchCaps {
        max_items: 8,
        max_tokens: 64,
        max_image_patches: 8,
        max_video_frames: 8,
    };
    let backend_short_chunk =
        MockBackend { drop_last_image: true, ..MockBackend::new() };
    let (tx3, rx3) = mpsc::sync_channel(4);
    let (jc, rc) = make_job(
        vec![
            PreparedItem::Image(fake_image(2, 2, 1)),
            PreparedItem::Image(fake_image(2, 2, 2)),
            PreparedItem::Image(fake_image(2, 2, 3)),
        ],
        true,
        DIM,
    );
    tx3.send(jc).expect("send c");
    drop(tx3);

    run_worker_loop(&backend_short_chunk, rx3, small_caps);
    let err_c = rc.recv().expect("c").unwrap_err();
    assert!(format!("{err_c:#}").contains("returned 1 embeddings for 2 image inputs"));
}
