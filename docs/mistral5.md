# Mistral 5 Nano Preview on Linux

Use the [original NemoChonk Nano checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
Review the model license there before downloading. Keep `params.json`,
`tekken.json`, `consolidated.safetensors.index.json` and all four shards
together. The directory takes about 63.3 GB. No conversion is needed.

```sh
model=~/models/NemoChonk-Nano-95B-A7B-Preview
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir "$model"
./target/release/lily --model "$model" --bind 127.0.0.1:8080 --stats-db off
```

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral-5-nano","reasoning_effort":"low","max_tokens":512,
       "messages":[{"role":"user","content":"What is 17 times 23?"}]}'
```

Chat uses Tekken v15. Only template markup becomes special tokens. A
message quoting `[/INST]` stays inside its turn. The three effort levels
are low, high (default) and max. For OpenAI clients, medium maps to high,
xhigh to max, and disabled thinking to low. Even low can produce a
`[THINK]` block. Allow enough tokens for both reasoning and the answer.
There is no forced reasoning cutoff. The sampling defaults are temperature
1, top-p 1 and min-p 0.005, subject to Lily's sampler candidate cap.
For raw completions include any desired BOS and control tokens yourself.

## Memory and limits

The Vulkan graph keeps about 57.9 GB of weights resident when the
device budget covers them, scratch and a full session (at least 60 GB).
With a smaller budget, for example `--memory-limit-gb 24`, Lily keeps the
dense weights resident and uses the remaining space for a least recently
used expert cache per layer. Very small budgets share one staging area
across layers. The startup log reports the placement and prompt chunk
size. `Cached(n)` means n slots per layer, `Shared(n)` means n slots in
total. `LILY_EXPERT_SLOTS` caps the total slot count (minimum 10).

These budgets target Apple Silicon on Linux. On a Radeon iGPU with
512 MiB of dedicated VRAM, the driver reported a much larger usable heap
but failed GPU address mapping during a 20 GiB run (Linux 7.3.8,
2026-12-17). The submission thread blocked in the kernel even after the
server stopped listening. Avoid running the full checkpoint there.

The small-memory path needs about 10 GB for the dense weights plus
space for the tokenizer, scratch and sessions. Each router waits for the
GPU to select its ten experts. A cold decode step reads about 936 MB from
the checkpoint. Use local SSD storage.

Each active session has about 32 MB of recurrent state plus 20 KiB per
token for keys, values and indexer keys. A checkpoint copies only the
recurrent state.

This implementation covers single-sequence text generation, streaming,
tools and session reuse in memory and on disk. GPU prefill normally
processes up to eight tokens together. Streamed experts shared by several
rows in the chunk are read just once. The server caps context at 262,144
tokens. Start with short prompts. Vision, batched decode and the Flash variant are
unsupported. The graph uses float32 caches regardless of `--kv-cache`.
It uses BF16 dense weights directly, with float32 accumulation and no
runtime FP8 rounding. Expect differences from the NVIDIA FP8 path.

## ANE prefill

On a Linux system with a supported ANE, try FP16 prefill with the resident
checkpoint. Lily compiles the selected GDP projections at startup.

```sh
LILY_ANE_PREFILL=fp16 ./target/release/lily --model "$model" \
  --bind 127.0.0.1:8080 --stats-db off
```

Look for `Nano ANE: 8 GDP programs` in the startup log. Each program
projects the same input to queries, keys, values and output gates. While
it runs, Borealis evaluates the routed experts from the pre-attention
residual. The recurrent updates and sparse attention stay on the GPU.
Only prompt processing uses the ANE. Short tails, decoding, MTP proposals
and verification use the original GPU weights.

The loader requires Linux ANE ABI v3 with DMA-BUF and sync file support.
It reserves space for the requested context and speculation before adding
programs. It selects up to eight routed GDP layers, starting at the
output end to limit how far FP16 differences propagate. A smaller
budget can reduce this count. With streamed experts, no compatible ANE
or insufficient memory, Lily keeps GPU prefill. An execution error fails
the request because the recurrent state may already have advanced.

The ANE uses FP16 activations and its own FP16 copy of the projection
weights. Eight layers require about 1.8 GB of memory outside Vulkan.
Rounding can change routing, logits and generated tokens. Disk sessions
are separated by precision, layer count and chunk settings.

- `LILY_ANE_PREFILL=0` keeps all operations on the GPU.
- `LILY_ANE_PREFILL_M` sets the ANE chunk width (default 128).
  `LILY_ANE_PREFILL_MIN_ROWS` sets the smallest eligible chunk (default 32).
- `LILY_ANE_PREFILL_LAYERS` can lower the eight-layer cap.
- For a GPU-only control at the same width, set `LILY_ANE_PREFILL=0` and
  `LILY_PREFILL_CHUNK=128`. Both width settings take powers of two from
  8 through 256. The ANE minimum must fit the selected width.

To compare the final distributions with GPU-only prefill, including the
transition to sparse attention, run the checkpoint test on an idle machine.

```sh
LILY_MISTRAL5_DIR="$model" LILY_ANE_PREFILL=fp16 cargo test --release \
  --locked --lib nano_ane_matches_gpu_prefill -- --ignored --nocapture
```

### M5 Max measurements

On 17 December 2026 the 128 GB M5 Max ran Linux 7.3.0 with Borealis,
mains power and maximum fans. Each row is the median of three warmed
runs interleaved across the same binary. The workload used the first
1,024 tokens of the Python reference followed by 64 greedy decode steps
with adaptive MTP. All nine runs generated the same 64 tokens.

| Prefill | Prompt tokens/s (range) | Prompt time | Decode tokens/s |
| --- | ---: | ---: | ---: |
| GPU, 8 rows | 189.9 (189.7–190.1) | 5.392 s | 66.3 |
| GPU, 128 rows | 224.6 (224.4–224.6) | 4.560 s | 66.3 |
| GPU + ANE, 128 rows | 235.9 (235.8–236.0) | 4.341 s | 65.2 |

Wider GPU batches saved 832 ms. The ANE saved another 219 ms at the
same width. The difference in decode speed falls within normal run
variation. The ANE setup took 1.7–1.9 seconds once per model load, so
a warm server benefits more than a single short request.

```sh
for mode in 0:8 0:128 fp16:128; do
  width=${mode#*:}
  LILY_ANE_PREFILL=${mode%:*} LILY_PREFILL_CHUNK="$width" \
    LILY_ANE_PREFILL_M="$width" ./target/release/lily-bench \
    --model "$model" --prompt-text tools/reference/mistral5_reference.py \
    --prompt-len 1024 --decode-steps 64 --drafts 3 --json-out "nano-$mode.json"
done
```

The GPU-only paths produced identical logits and MTP proposals on
129- and 2,051-token inputs. With the last eight routed GDP projections
on the ANE, the top token stayed the same and KL divergence from the
GPU distribution was 0.000003 and 0.000010 respectively. An earlier
experiment using the first twelve GDP layers changed the top token on
the longer input (KL 1.296). This is why Lily limits the offload to late
layers and leaves it opt-in.

## Multi-token prediction

The server uses the checkpoint's MTP layer when all experts fit and
there is room for the extra weights, verification scratch and requested
session. With streamed experts or a tight budget, the server keeps using
plain decoding. Check the startup log for placement and verification width.

By default Lily starts each request with two neural proposals. The shared
depth controller uses recent acceptance and step times to choose between
zero and three. Repeated full matches let it try the third prediction.
A miss on a longer chain brings it back to two. When plain steps win,
Lily periodically probes MTP again. A confidence gate always keeps the
first proposal and trims the tail at the first low-confidence position.
The thresholds are 0.4 for the second position and 0.3 for the third,
using the raw softmax maximum before temperature and truncation.

ContextCopy can replace the neural chain when the current suffix matches
12 or more earlier tokens. It proposes up to seven tokens, then up to
15 on a 64-token match after a fully accepted copy. During a sustained
match Lily can skip the neural pass. This works for greedy and sampled
requests. A copied token has proposal probability one, so the same
rejection sampler can check it against the target.

- `--mtp-drafts 0` turns off speculation. A positive value caps the neural
  chain at up to three. Exact suffix copies have a separate limit.
- `LILY_ADAPTIVE_DEPTH=0` fixes the requested neural depth (default two).
- `LILY_DRAFT_GATE=0` disables confidence trimming.
- `LILY_CONTEXT_COPY=0` disables copies and their extra scratch space.

The draft layer combines the next token's embedding with the preceding
hidden state. Each subsequent proposal uses the draft layer's own output.
The target checks the whole chain in one pass. On rejection Lily restores
the recurrent state at the accepted prefix and discards the unused cache
entries. Sampling uses the proposal probabilities for rejection sampling.
Greedy decoding checks each proposal against the target's top token.

MTP needs a budget of 60.3 GB plus the session reserve. It adds 12 KiB per
recurrent snapshot and 2.5 KiB per cached token. Plain and MTP sessions
have separate disk formats. With another 480 MiB free, Lily packs a Q4
copy of the vocabulary projection at load time to reduce draft bandwidth.
The target always uses the checkpoint's BF16 projection. Set
`LILY_NANO_BF16_DRAFT=1` to use it for proposals too.

After reserving the session and draft projection, Lily allows 480 MiB
of extra scratch for a 16-row verifier or 160 MiB for eight rows. With
less room it uses the original four rows. One row holds the pending
token. The prompt chunk width is independent of the verification width.

To compare fixed depths, use a real text file with at least 256 tokens.
The JSON reports include generated token IDs and the speculative runs
also report accepted and drafted counts.

```sh
for n in 0 1 2 3; do
  LILY_ADAPTIVE_DEPTH=0 LILY_DRAFT_GATE=0 LILY_CONTEXT_COPY=0 \
    ./target/release/lily-bench \
    --model "$model" --prompt-text prompt.txt --prompt-len 256 \
    --decode-steps 128 --drafts "$n" --json-out "nano-$n.json"
done
```

For the normal adaptive policy, run `lily-bench --drafts 3` without those
environment overrides. Set `LILY_TRACE_SPEC=1` to inspect draft lengths and
copy decisions on a synthetic prompt. The trace includes token IDs.

## Checking numerics

The [Mistral reference](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/main/vllm/models/mistral/mistral_large5/nvidia)
describes the three wide residual streams, three sequential delta updates
per GDP layer, and shortcut MoE. The router and latent input read the
pre-mixer streams. The shared expert reads after the mixer. DSA switches
from dense attention to the highest-scoring 2,048 positions at token
2,049. There is no rotary transform.

Run separately from a server. The CPU check replays the same tokens and
compares the recorded logits with the float32 equations.

```sh
printf '[1,36]\n' > /tmp/nano-ids.json
./target/release/lily-probe --model "$model" --tokens /tmp/nano-ids.json \
  --max-tokens 1 --out /tmp/nano-probe.json
.venv/bin/python tools/reference/mistral5_reference.py "$model" /tmp/nano-probe.json
.venv/bin/python tools/reference/mistral5_reference.py "$model" /tmp/nano-ids.json --drafts 3
LILY_MISTRAL5_DIR="$model" cargo test --locked --lib mistral5 -- --ignored --test-threads=1 --skip nano_ane_matches_gpu_prefill
```
