//! Single-sequence Vulkan graph. Keep routing on device for resident banks.
//! In the small-memory path a router fence makes just the ten selected
//! expert IDs visible before reusing the previous layer's staging buffers.

use super::{CONTEXT, ROWS, VOCAB, weights::*};
use crate::{
    engine::{
        DecodeStateApi, Draw, LanguageModel, LoadOptions, ScratchApi, Segment,
        SnapshotApi,
    },
    kernels::sample::{SamplerScratch, sample_f32},
    metal::{Buffer, ComputePass, EncodedPass, Grid, MetalContext, MslVersion, Param},
    tensor::{DType, Tensor},
};
use anyhow::{Result, ensure};
use std::{io::Read as IoRead, path::Path};

const GDP_WORDS: usize = 24 * 64 * 128 + 3 * (3072 + 9216 + 4608);
const RECURRENT: usize = 32 * GDP_WORDS;
const KV_WIDTHS: [usize; 3] = [256, 256, 128];
const TOKEN_BYTES: usize = 8 * (256 + 256 + 128) * 4;

pub struct Nano {
    w: Weights,
    placement: Placement,
    buffers: Vec<Buffer>,
    limit: Option<u64>,
    context: usize,
    format: String,
}
pub struct State {
    pos: usize,
    cap: usize,
    max_cap: usize,
    recurrent: Tensor,
    kv: Vec<Tensor>,
}
pub struct Snapshot {
    pos: usize,
    recurrent: Tensor,
}
impl SnapshotApi for Snapshot {
    fn pos(&self) -> usize {
        self.pos
    }
    fn bytes(&self) -> usize {
        self.recurrent.byte_len()
    }
    fn layout(&self) -> Result<Vec<Segment>> {
        Ok(layout(self.pos, &self.recurrent))
    }
}
fn layout(pos: usize, recurrent: &Tensor) -> Vec<Segment> {
    vec![
        Segment::Bytes((pos as u64).to_le_bytes().to_vec()),
        Segment::tensor(recurrent),
    ]
}

fn f32s(ctx: &MetalContext, n: usize) -> Result<Tensor> {
    Tensor::uninit(ctx, &[n], DType::F32)
}
impl DecodeStateApi for State {
    type Snapshot = Snapshot;
    fn pos(&self) -> usize {
        self.pos
    }
    fn capacity(&self) -> usize {
        self.cap
    }
    fn advance(&mut self, n: usize) {
        self.pos += n;
    }
    fn reset(&mut self) -> Result<()> {
        self.recurrent.zero_fill();
        self.pos = 0;
        Ok(())
    }
    fn bytes(&self) -> usize {
        self.recurrent.byte_len() + TOKEN_BYTES * self.cap
    }
    fn ensure_capacity(&mut self, ctx: &MetalContext, n: usize) -> Result<()> {
        if n <= self.cap {
            return Ok(());
        }
        ensure!(
            n <= self.max_cap,
            "Mistral 5 Nano context exceeds {} tokens",
            self.max_cap
        );
        let cap = n.max(2 * self.cap).min(self.max_cap);
        let mut kv = Vec::new();
        for j in 0..24 {
            let width = KV_WIDTHS[j % 3];
            let buf = f32s(ctx, width * cap)?;
            if self.pos > 0 {
                copy(&buf, &self.kv[j], self.pos * width)?;
            }
            kv.push(buf);
        }
        self.kv = kv;
        self.cap = cap;
        Ok(())
    }
    fn snapshot(&self, ctx: &MetalContext) -> Result<Snapshot> {
        Ok(Snapshot {
            pos: self.pos,
            recurrent: Tensor::from_bytes(
                ctx,
                self.recurrent.contents(),
                &[RECURRENT],
                DType::F32,
            )?,
        })
    }
    fn restore(&mut self, _: &MetalContext, s: &Snapshot) -> Result<()> {
        ensure!(s.pos <= self.cap, "snapshot exceeds cache");
        self.recurrent.write_bytes(s.recurrent.contents())?;
        self.pos = s.pos;
        Ok(())
    }
    fn live_layout(&self) -> Result<Vec<Segment>> {
        Ok(layout(self.pos, &self.recurrent))
    }

    fn prefix_layout(&self, n: usize) -> Result<Vec<Segment>> {
        ensure!(n <= self.pos, "Nano prefix exceeds live state");
        self.kv
            .iter()
            .enumerate()
            .map(|(i, t)| Ok(Segment::tensor(&t.view(0, &[n * KV_WIDTHS[i % 3]])?)))
            .collect()
    }

    fn read_prefix(
        &mut self,
        ctx: &MetalContext,
        written: usize,
        n: usize,
        r: &mut dyn IoRead,
    ) -> Result<()> {
        ensure!(n <= written && written <= CONTEXT, "invalid Nano prefix length");
        self.ensure_capacity(ctx, n)?;
        for (i, t) in self.kv.iter().enumerate() {
            let width = KV_WIDTHS[i % 3];
            t.view(0, &[n * width])?.fill_from(r)?;
            let tail = ((written - n) * width * 4) as u64;
            let skipped = std::io::copy(&mut r.take(tail), &mut std::io::sink())?;
            ensure!(skipped == tail, "truncated Nano prefix");
        }
        ensure!(r.read(&mut [0])? == 0, "trailing Nano prefix data");
        Ok(())
    }
    fn copy_prefix_from(
        &mut self,
        ctx: &MetalContext,
        src: &Self,
        n: usize,
    ) -> Result<()> {
        ensure!(n <= src.pos, "prefix exceeds source");
        self.ensure_capacity(ctx, n)?;
        if n > 0 {
            for (j, (to, from)) in self.kv.iter().zip(&src.kv).enumerate() {
                copy(to, from, n * KV_WIDTHS[j % 3])?;
            }
        }
        Ok(())
    }
}
fn copy(dst: &Tensor, src: &Tensor, n: usize) -> Result<()> {
    dst.view(0, &[n])?.write_bytes(src.view(0, &[n])?.contents())
}

pub struct Scratch {
    next: Tensor,
    inputs: Tensor,
    logits: Tensor,
    sampler: SamplerScratch,
    wide: Tensor,
    x: Tensor,
    update: Tensor,
    shortcut: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gate: Tensor,
    beta: Tensor,
    decay: Tensor,
    mixed: Tensor,
    iq: Tensor,
    ik: Tensor,
    iw: Tensor,
    scores: Tensor,
    selected: Tensor,
    router: Tensor,
    ids: Tensor,
    weights: Tensor,
    latent: Tensor,
    mid: Tensor,
    expert: Tensor,
    routed: Tensor,
}
impl ScratchApi for Scratch {
    fn next_token(&self) -> &Tensor {
        &self.next
    }
    fn logits(&self) -> &Tensor {
        &self.logits
    }
    fn begin_request(&self) {
        self.sampler.reset_counts();
    }
}
impl LanguageModel for Nano {
    type State = State;
    type Scratch = Scratch;
    const MODEL_ID: &'static str = "mistral-5-nano";
    fn load(ctx: &MetalContext, dir: &Path, o: &LoadOptions) -> Result<Self> {
        super::config(dir)?;
        crate::instance::acquire()?;
        ensure!(
            o.mmproj.is_none() && o.dflash2.is_none() && o.loop_sidecar.is_none(),
            "Mistral 5 Nano does not support sidecars"
        );
        let budget = o
            .memory_limit
            .unwrap_or(u64::MAX)
            .min(ctx.heap_budget().unwrap_or(ctx.recommended_working_set() as u64));
        // Reserve the requested session including recurrent checkpoints.
        // 58 GB covers the 57.91 GB resident weights and device scratch.
        let checkpoints = o.session_checkpoints.unwrap_or(0);
        let fixed = (RECURRENT * 4 * (1 + checkpoints)) as u64;
        let requested =
            o.session_context.as_ref().map_or(0, |s| s.max_seq.min(CONTEXT));
        ensure!(
            budget >= 11_000_000_000,
            "Mistral 5 Nano needs at least 11 GB even with streamed experts"
        );
        let session = fixed + (requested * TOKEN_BYTES) as u64;
        let fit = if budget >= 60_000_000_000u64.max(58_000_000_000 + session) {
            MOE_LAYERS * 512
        } else {
            // Keep headroom for the page cache on a machine with no
            // explicit process limit. Dense weights alone take 9.98 GB.
            let target = budget
                .min(ctx.recommended_working_set().saturating_sub(6 << 30) as u64);
            ((target.saturating_sub(10_500_000_000 + session) / EXPERT_BYTES) as usize)
                .clamp(ROWS * 10, MOE_LAYERS * 512 - 1)
        };
        let slots = std::env::var("LILY_EXPERT_SLOTS")
            .ok()
            .map(|s| s.parse::<usize>())
            .transpose()?
            .or(o.expert_slots)
            .unwrap_or(fit);
        let placement = Placement::plan(slots.min(fit))?;
        eprintln!(
            "Mistral 5 Nano: BF16 and MXFP4, experts {placement:?}, prefill {} rows",
            placement.rows()
        );
        let mut hash = crate::sha256::Sha256::new();
        for name in
            ["params.json", "consolidated.safetensors.index.json", "tekken.json"]
        {
            hash.update(&std::fs::read(dir.join(name))?);
        }
        let format =
            format!("mistral5-nano-f32-v1-{}", crate::sha256::hex(&hash.finish()));
        let recording = ctx.record_buffers()?;
        let w = Weights::load(ctx, dir, placement)?;
        let buffers = recording.finish();
        let available =
            budget.saturating_sub(ctx.current_allocated() as u64 + fixed + (64 << 20));
        let context = CONTEXT.min((available / TOKEN_BYTES as u64) as usize);
        ensure!(context >= 4, "no room for a Nano session");
        Ok(Self { w, placement, buffers, limit: o.memory_limit, context, format })
    }
    fn weight_buffers(&self) -> Vec<Buffer> {
        self.buffers.clone()
    }
    fn memory_limit(&self) -> Option<u64> {
        self.limit
    }
    fn max_position_embeddings(&self) -> usize {
        self.context
    }
    fn persistence_format(&self) -> Option<String> {
        Some(self.format.clone())
    }
    fn read_snapshot(
        &self,
        ctx: &MetalContext,
        r: &mut dyn IoRead,
    ) -> Result<Snapshot> {
        let mut bytes = [0; 8];
        r.read_exact(&mut bytes)?;
        let pos = usize::try_from(u64::from_le_bytes(bytes))?;
        ensure!(pos <= CONTEXT, "invalid Nano snapshot position");
        let recurrent = f32s(ctx, RECURRENT)?;
        recurrent.fill_from(r)?;
        Ok(Snapshot { pos, recurrent })
    }
    fn session_bytes(&self, capacity: usize, checkpoints: usize) -> Option<u64> {
        Some((capacity * TOKEN_BYTES + (1 + checkpoints) * RECURRENT * 4) as u64)
    }
    fn cache_budget_floor(&self) -> Option<usize> {
        Some(2 * RECURRENT * 4 + 4096 * TOKEN_BYTES)
    }
    fn eos_token_ids(&self) -> Vec<u32> {
        vec![2]
    }
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn kv_format_name(&self) -> &'static str {
        "f32"
    }
    fn bytes_per_token(&self) -> usize {
        TOKEN_BYTES
    }
    fn default_mtp_drafts(&self, _: &MetalContext) -> usize {
        0
    }
    // A streaming step submits intermediate passes. Never encode it ahead
    // of the previous draw or across a checkpoint boundary.
    fn uses_adaptive_decode(&self) -> bool {
        self.placement != Placement::Resident
    }
    fn new_state(&self, ctx: &MetalContext, capacity: usize) -> Result<State> {
        let mut state = State {
            pos: 0,
            cap: 0,
            max_cap: self.context,
            recurrent: Tensor::zeros(ctx, &[RECURRENT], DType::F32)?,
            kv: Vec::new(),
        };
        state.ensure_capacity(ctx, capacity.max(1))?;
        Ok(state)
    }
    fn new_scratch_with_capacity(
        &self,
        ctx: &MetalContext,
        _: usize,
    ) -> Result<Scratch> {
        let f = |n| f32s(ctx, ROWS * n);
        let u = |n| Tensor::zeros(ctx, &[n], DType::U32);
        Ok(Scratch {
            next: u(2)?,
            inputs: u(ROWS)?,
            logits: f32s(ctx, VOCAB)?,
            sampler: SamplerScratch::new(ctx, VOCAB)?,
            wide: f(9216)?,
            x: f(3072)?,
            update: f(3072)?,
            shortcut: f(3072)?,
            q: f(4096)?,
            k: f(9216)?,
            v: f(4608)?,
            gate: f(1536)?,
            beta: f(72)?,
            decay: f(24)?,
            mixed: f(4096)?,
            iq: f(512)?,
            ik: f(128)?,
            iw: f(4)?,
            scores: f(CONTEXT)?,
            selected: u(ROWS * 2048)?,
            router: f(512)?,
            ids: u(ROWS * 10)?,
            weights: f(10)?,
            latent: f(768)?,
            mid: f(40960)?,
            expert: f(7680)?,
            routed: f(3072)?,
        })
    }
    fn prefill(
        &self,
        ctx: &MetalContext,
        state: &mut State,
        s: &mut Scratch,
        tokens: &[u32],
        draw: Option<Draw<'_>>,
    ) -> Result<()> {
        ensure!(
            tokens.iter().all(|&t| (t as usize) < VOCAB),
            "token outside Nano vocabulary"
        );
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        let mut chunks = tokens.chunks(self.placement.rows()).peekable();
        while let Some(chunk) = chunks.next() {
            let input = s.inputs.view(0, &[chunk.len()])?;
            input.write_bytes(bytemuck::cast_slice(chunk))?;
            let sample =
                if chunks.peek().is_none() { draw.map(|d| (0, d)) } else { None };
            self.encode(ctx, state, s, &input, sample)?.commit()?.wait()?;
            state.advance(chunk.len());
        }
        Ok(())
    }
    fn prefill_chunk_tokens(&self) -> Option<usize> {
        Some(self.placement.rows())
    }
    fn prefill_until(
        &self,
        ctx: &MetalContext,
        state: &mut State,
        s: &mut Scratch,
        tokens: &[u32],
        vision: Option<&crate::qwen4exp::VisionInput<'_>>,
        stop: &dyn Fn() -> bool,
    ) -> Result<usize> {
        ensure!(vision.is_none(), "Mistral 5 Nano supports text only");
        state.ensure_capacity(ctx, state.pos + tokens.len())?;
        for (i, chunk) in tokens.chunks(self.placement.rows()).enumerate() {
            if stop() {
                return Ok(i * self.placement.rows());
            }
            self.prefill(ctx, state, s, chunk, None)?;
        }
        Ok(tokens.len())
    }
    fn prepare_step_inputs(&self, _: &mut State, _: &Scratch, t: u32) -> Result<()> {
        ensure!((t as usize) < VOCAB, "token outside Nano vocabulary");
        Ok(())
    }
    fn encode_decode_step<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &State,
        s: &Scratch,
        input: usize,
        output: usize,
        draw: Draw<'_>,
    ) -> Result<EncodedPass<'a>> {
        self.encode(ctx, state, s, &s.next.view(input, &[1])?, Some((output, draw)))
    }
}

struct Graph<'a> {
    ctx: &'a MetalContext,
    pass: ComputePass<'a>,
    rows: usize,
}
impl Graph<'_> {
    fn run(
        &self,
        name: &'static str,
        t: &[&Tensor],
        params: &[usize],
        groups: (usize, usize),
        threads: usize,
    ) -> Result<()> {
        self.dispatch(name, t, params, (groups.0, groups.1, self.rows), threads)
    }
    fn dispatch(
        &self,
        name: &'static str,
        t: &[&Tensor],
        params: &[usize],
        groups: (usize, usize, usize),
        threads: usize,
    ) -> Result<()> {
        let pipeline = self.ctx.pipeline(name, "", MslVersion::V3_1)?;
        let buffers: Vec<_> = t.iter().map(|v| v.binding()).collect();
        let args: Vec<_> = params.iter().map(|&v| Param::U32(v as u32)).collect();
        self.pass.dispatch_with(
            &pipeline,
            &buffers,
            &args,
            Grid::Threadgroups { groups, threadgroup: (threads, 1, 1) },
        )
    }
    fn linear(&self, w: &Tensor, x: &Tensor, y: &Tensor, activate: bool) -> Result<()> {
        let (n, k) = (w.shape()[0], w.shape()[1]);
        ensure!(
            x.numel() >= k * self.rows
                && y.numel() >= n * self.rows
                && n.is_multiple_of(4)
                && k.is_multiple_of(4),
            "invalid Nano projection"
        );
        self.dispatch(
            if self.rows == 1 { "nano_linear" } else { "nano_linear8" },
            &[w, x, y],
            &[k, activate as usize, self.rows],
            (n.min(131072) / 4, n.div_ceil(131072), 1),
            128,
        )
    }
    fn read(&self, s: &Scratch, r: &Read, dst: &Tensor) -> Result<()> {
        self.run("nano_read", &[&s.wide, &r.mix, &r.norm, dst], &[], (1, 1), 256)
    }
    fn write(&self, s: &Scratch, c: &Connection, routed: bool) -> Result<()> {
        self.run(
            "nano_write",
            &[&s.wide, &s.update, &s.routed, &c.write, &c.keep],
            &[routed as usize],
            (12, 1),
            256,
        )
    }
    fn gdp(&self, s: &Scratch, g: &Gdp, state: &Tensor, slot: usize) -> Result<()> {
        let offset = slot * GDP_WORDS;
        let mut history = offset + 24 * 64 * 128;
        for (x, w) in [&s.q, &s.k, &s.v].into_iter().zip(&g.conv) {
            let n = w.shape()[0];
            self.dispatch(
                "nano_conv",
                &[x, w, &state.view(history, &[n * 3])?],
                &[self.rows],
                (n / 256, 1, 1),
                256,
            )?;
            history += n * 3;
        }
        self.linear(&g.gate, &s.x, &s.gate, false)?;
        self.linear(&g.beta, &s.x, &s.beta, false)?;
        self.linear(&g.decay, &s.x, &s.decay, false)?;
        let matrix = state.view(offset, &[24 * 64 * 128])?;
        self.dispatch(
            "nano_gdp",
            &[
                &s.q, &s.k, &s.v, &s.beta, &s.decay, &g.a, &g.dt, &s.gate, &matrix,
                &s.mixed,
            ],
            &[self.rows],
            (384, 1, 1),
            128,
        )?;
        self.run("nano_gate_norm", &[&s.mixed, &g.norm], &[], (24, 1), 32)
    }
    fn sparse(
        &self,
        s: &Scratch,
        idx: &Indexer,
        state: &State,
        slot: usize,
        a: &Attention,
    ) -> Result<()> {
        let pos = state.pos;
        let kv = &state.kv[slot * 3..];
        self.linear(&a.k, &s.x, &kv[0].view(pos * 256, &[self.rows * 256])?, false)?;
        self.linear(&a.v, &s.x, &kv[1].view(pos * 256, &[self.rows * 256])?, false)?;
        self.linear(&idx.k, &s.x, &s.ik, false)?;
        self.run(
            "nano_norm",
            &[
                &s.ik,
                &idx.k_norm[0],
                &idx.k_norm[1],
                &kv[2].view(pos * 128, &[self.rows * 128])?,
            ],
            &[128, 1],
            (1, 1),
            256,
        )?;
        if pos + self.rows > 2048 {
            self.run(
                "nano_norm",
                &[&s.x, &idx.q_norm[0], &idx.q_norm[1], &s.update],
                &[3072, 1],
                (1, 1),
                256,
            )?;
            self.linear(&idx.q, &s.update, &s.iq, false)?;
            self.linear(&idx.weights, &s.x, &s.iw, false)?;
            let n = pos + 1;
            self.run(
                "nano_scores",
                &[&kv[2], &s.iq, &s.iw, &s.scores],
                &[n],
                (
                    (pos + self.rows).div_ceil(8).min(32768),
                    (pos + self.rows).div_ceil(262144),
                ),
                256,
            )?;
            self.run("nano_select", &[&s.scores, &s.selected], &[n], (1, 1), 256)?;
        }
        self.run(
            "nano_mqa",
            &[&s.q, &kv[0], &kv[1], &s.selected, &s.mixed],
            &[pos + 1],
            (16, 1),
            256,
        )
    }
    fn route(&mut self, s: &Scratch, r: &Routed, stream: bool) -> Result<()> {
        self.linear(&r.gate, &s.shortcut, &s.router, false)?;
        self.run(
            "nano_route",
            &[&s.router, &r.bias, &s.ids, &s.weights],
            &[],
            (1, 1),
            32,
        )?;
        if stream {
            let completed = std::mem::replace(&mut self.pass, self.ctx.begin()?);
            completed.commit_wait()?;
            let ids = s.ids.view(0, &[self.rows * 10])?;
            let slots = r.bank.stage(&ids.to_u32()?)?;
            ids.write_bytes(bytemuck::cast_slice(&slots))?;
        }
        self.linear(&r.down, &s.shortcut, &s.latent, false)?;
        let b = &r.bank.data;
        self.run(
            "nano_expert",
            &[&b[0], &b[1], &s.ids, &s.latent, &s.mid],
            &[768],
            (1024, 10),
            128,
        )?;
        self.run(
            "nano_expert",
            &[&b[2], &b[3], &s.ids, &s.mid, &s.expert],
            &[4096],
            (192, 10),
            128,
        )?;
        self.run(
            "nano_combine",
            &[&s.expert, &s.weights, &s.latent],
            &[],
            (3, 1),
            256,
        )?;
        self.run(
            "nano_norm",
            &[&s.latent, &r.norm, &r.norm, &s.latent],
            &[768, 0],
            (1, 1),
            256,
        )?;
        self.linear(&r.up, &s.latent, &s.routed, false)
    }
}
impl Nano {
    fn encode<'a>(
        &self,
        ctx: &'a MetalContext,
        state: &State,
        s: &Scratch,
        token: &Tensor,
        draw: Option<(usize, Draw<'_>)>,
    ) -> Result<EncodedPass<'a>> {
        ensure!(
            (1..=ROWS).contains(&token.numel())
                && state.pos + token.numel() <= state.cap,
            "Nano cache exhausted"
        );
        let mut g = Graph { ctx, pass: ctx.begin()?, rows: token.numel() };
        g.run("nano_embed", &[&self.w.embedding, token, &s.wide], &[], (12, 1), 256)?;
        let (mut recurrent, mut sparse) = (0, 0);
        for b in &self.w.blocks {
            let routed = b.ffn.as_ref().and_then(|f| f.routed.as_ref());
            if let Some(r) = routed {
                g.read(s, &r.shortcut, &s.shortcut)?;
            }
            if let Some(a) = &b.attention {
                g.read(s, &a.conn.read, &s.x)?;
                g.linear(&a.q, &s.x, &s.q, false)?;
                match &a.mixer {
                    Mixer::Gdp(m) => {
                        g.linear(&a.k, &s.x, &s.k, false)?;
                        g.linear(&a.v, &s.x, &s.v, false)?;
                        g.gdp(s, m, &state.recurrent, recurrent)?;
                        recurrent += 1;
                    }
                    Mixer::Sparse(m) => {
                        g.sparse(s, m, state, sparse, a)?;
                        sparse += 1;
                    }
                }
                g.linear(&a.out, &s.mixed, &s.update, false)?;
                g.write(s, &a.conn, false)?;
            }
            if let Some(f) = &b.ffn {
                if let Some(r) = routed {
                    g.route(s, r, self.placement != Placement::Resident)?;
                }
                g.read(s, &f.conn.read, &s.x)?;
                g.linear(&f.w1, &s.x, &s.mid, true)?;
                g.linear(&f.w2, &s.mid, &s.update, false)?;
                g.write(s, &f.conn, routed.is_some())?;
            }
        }
        if let Some((slot, d)) = draw {
            g.read(s, &self.w.readout, &s.x)?;
            let last = s.x.view((g.rows - 1) * 3072, &[3072])?;
            g.rows = 1;
            g.linear(&self.w.output, &last, &s.logits, false)?;
            sample_f32(
                ctx,
                &g.pass,
                &s.logits,
                &s.sampler,
                d.params,
                d.step,
                &s.next.view(slot, &[1])?,
            )?;
        }
        g.pass.end()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/mistral5_gpu.rs"]
mod tests;
