"""Float32 CPU oracle for the Mistral 5 Nano Vulkan graph on Linux.

Run with a JSON list of token IDs, or the output of lily-probe to check
teacher-forced top logits. Only the selected experts are materialized.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import pwd
import socket

import numpy as np


def lock():
    machine = Path("/etc/machine-id")
    tag = machine.read_text().strip().lower() if machine.exists() else ""
    if len(tag) != 32 or any(c not in "0123456789abcdef" for c in tag):
        tag = "".join(c if c.isascii() and (c.isalnum() or c in "-_") else "_"
                      for c in socket.gethostname()) or "unnamed"
    home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    folder = home / ".cache/lily"
    folder.mkdir(mode=0o700, exist_ok=True, parents=True)
    handle = (folder / f"instance.{tag}.lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(75)
    return handle


def load(folder):
    tensors = {}
    for file in sorted(folder.glob("consolidated-*.safetensors")):
        with file.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(size))
        mm = np.memmap(file, mode="r", dtype=np.uint8)
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            lo, hi = meta["data_offsets"]
            dtype = {"BF16": "<u2", "F32": "<f4", "U8": "u1"}.get(meta["dtype"])
            if dtype:
                tensors[name] = mm[8 + size + lo:8 + size + hi].view(dtype).reshape(meta["shape"])
    return tensors


def bf(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def norm(x, w):
    return x * w / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-5)


def layernorm(x, w, b):
    return (x - x.mean()) / np.sqrt(x.var() + 1e-6) * w + b


def relu2(x):
    return (16 * np.tanh(np.maximum(x, 0) / 16))**2


def expert(t, key, x):
    w = t[key + ".weight"]
    scales = t[key + ".weight_scale"]
    codes = np.stack([w & 15, w >> 4], axis=-1).reshape(len(w), -1, 32)
    mag = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
    values = np.concatenate([mag, -mag])[codes]
    weights = np.ldexp(values, scales.astype(np.int32)[:, :, None] - 127)
    return weights.reshape(len(w), -1) @ x


def gdp(w, x, cache):
    def conv(name, shape):
        y = w("w" + name + ".weight") @ x
        history = cache.setdefault(name, np.zeros((len(y), 4), dtype=np.float32))
        history[:, :-1] = history[:, 1:]
        history[:, -1] = y
        z = np.sum(history * w(name + "_conv1d.weight"), axis=1)
        return (z * sigmoid(z)).reshape(shape)

    def unit(x):
        return x / np.sqrt(np.sum(x*x, axis=-1, keepdims=True) + 1e-6)

    q = unit(conv("q", (24, 128)))
    k = unit(conv("k", (24, 3, 128)))
    v = conv("v", (24, 3, 64))
    beta = sigmoid(w("w_beta.weight") @ x).reshape(24, 3, 1)
    dt = w("w_decay.weight") @ x + w("decay.dt_bias")
    decay = np.exp(-np.exp(w("decay.A_log")) * np.logaddexp(0, dt))
    state = cache.setdefault("state", np.zeros((24, 64, 128), dtype=np.float32))
    state *= decay[:, None, None]
    for step in range(3):
        key = k[:, step]
        delta = beta[:, step] * (v[:, step] - np.einsum("hvk,hk->hv", state, key))
        state += delta[:, :, None] * key[:, None, :]
    y = np.einsum("hvk,hk->hv", state, q).flatten() / np.sqrt(np.float32(128))
    gate = w("wo_gate.weight") @ x
    return norm((y * gate * sigmoid(gate)).reshape(24, 64),
                w("o_norm.weight").reshape(24, 64)).flatten()


def mqa(w, x, cache, *, append_only=False):
    def ln(name, v):
        return layernorm(v, w("indexer." + name + ".weight"),
                         w("indexer." + name + ".bias"))
    cache.setdefault("k", []).append(w("wk.weight") @ x)
    cache.setdefault("v", []).append(w("wv.weight") @ x)
    cache.setdefault("i", []).append(ln("k_norm", w("indexer.wk.weight") @ x))
    if append_only:
        return
    q = (w("wq.weight") @ x).reshape(16, 256)
    k, v = np.array(cache["k"]), np.array(cache["v"])
    if len(k) > 2048:
        iq = (w("indexer.wq_b.weight") @ ln("q_input_norm", x)).reshape(4, 128)
        iw = w("indexer.weights_proj.weight") @ x
        scores = iw @ np.maximum(iq @ np.array(cache["i"]).T, 0)
        ids = np.argsort(-scores, kind="stable")[:2048]
        k, v = k[ids], v[ids]
    scores = q @ k.T / 16
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    return ((probs / probs.sum(axis=1, keepdims=True)) @ v).flatten()


def routed_experts(t, prefix, get, shortcut):
    scores = sigmoid(get("gate.weight") @ shortcut)
    ids = np.argsort(-(scores + t[prefix + "router_biases"]), kind="stable")[:10]
    weights = scores[ids] * 3.16 / scores[ids].sum()
    latent = get("routed_expert_down_proj.weight") @ shortcut
    routed = np.zeros_like(latent)
    for idx, weight in zip(ids, weights):
        key = prefix + f"experts.{idx}."
        mid = relu2(expert(t, key + "w1", latent))
        routed += weight * expert(t, key + "w2", mid)
    return get("routed_expert_up_proj.weight") @ norm(
        routed, get("routed_expert_norm.weight"))


def forward(t, pattern, cache, token):
    streams = np.tile(bf(t["tok_embeddings.weight"][token]), (3, 1))
    for i, kind in enumerate(pattern):
        if kind == "E":
            continue
        prefix = f"layers.{i}."

        def get(name):
            return bf(t[prefix + name])

        def read(name):
            return norm(sigmoid(get(name + "_connection.reader.read_logit")) @ streams,
                        get(name + "_norm.weight"))

        def write(name, y):
            key = name + "_connection.writer."
            streams[:] *= 1 - .1 * sigmoid(-get(key + "discount.retention_logit"))[:, None]
            streams[:] += 2 * sigmoid(get(key + "write_logit"))[:, None] * y

        moe = pattern[i + 1:i + 2] == "E"
        if moe:
            shortcut = norm(sigmoid(get("shortcut_moe_reader.read_logit")) @ streams,
                            get("shortcut_moe_pre_norm.weight"))
        if kind != "-":
            fn = gdp if kind == "M" else mqa
            y = fn(lambda name: get("attention." + name), read("attention"),
                   cache.setdefault(i, {}))
            write("attention", get("attention.wo.weight") @ y)
        if kind == "-" or moe:
            path = "shared_experts." if moe else "ffn.ffn."
            y = get(path + "w2.weight") @ relu2(get(path + "w1.weight") @ read("ffn"))
            if moe:
                y += routed_experts(t, prefix, get, shortcut)
            write("ffn", y)
    hidden = norm(sigmoid(bf(t["wide_residual_readout.read_logit"])) @ streams,
                  bf(t["norm.weight"]))
    return hidden


def mtp(t, cache, hidden, token, *, append_only=False):
    prefix = "mtp_layers.0."

    def get(name):
        return bf(t[prefix + name])

    e = norm(bf(t["tok_embeddings.weight"][token]), bf(t["mtp_norm_e.weight"]))
    h = norm(hidden, bf(t["mtp_norm_h.weight"]))
    residual = bf(t["mtp_linear.weight"]) @ np.concatenate([e, h])
    x = norm(residual, get("attention_norm.weight"))
    mixed = mqa(lambda name: get("attention." + name), x, cache, append_only=append_only)
    if append_only:
        return
    shortcut = norm(residual, get("shortcut_moe_pre_norm.weight"))
    residual += get("attention.wo.weight") @ mixed
    x = norm(residual, get("ffn_norm.weight"))
    shared = get("shared_experts.w2.weight") @ relu2(get("shared_experts.w1.weight") @ x)
    residual += shared + routed_experts(t, prefix, get, shortcut)
    return norm(residual, bf(t["mtp_norm.weight"]))


def logits_for(t, hidden):
    return np.concatenate([bf(chunk) @ hidden for chunk in np.array_split(t["output.weight"], 32)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("tokens", type=Path)
    parser.add_argument("--drafts", type=int, choices=range(4), default=0,
                        help="also print greedy BF16 MTP predictions for a token list")
    args = parser.parse_args()
    data = json.loads(args.tokens.read_text())
    probe = isinstance(data, dict)
    tokens = data["prompt_token_ids"] if probe else data
    if probe and args.drafts:
        parser.error("--drafts requires a JSON token list")
    if not tokens:
        parser.error("expected at least one token")
    pattern = json.loads((args.model / "params.json").read_text())["hybrid_layer_pattern"]
    with lock():
        tensors = load(args.model)
        cache, draft_cache = {}, {}
        hidden = None
        for token in tokens:
            if args.drafts and hidden is not None:
                mtp(tensors, draft_cache, hidden, token, append_only=True)
            hidden = forward(tensors, pattern, cache, token)
        for i, step in enumerate(data["steps"] if probe else [None]):
            logits = logits_for(tensors, hidden)
            ids = np.argsort(-logits)[:10]
            print(i, ids.tolist(), logits[ids].tolist(), flush=True)
            if probe:
                np.testing.assert_allclose(logits[step["ids"]], step["logits"], atol=0.05, rtol=0.001)
                if i + 1 < len(data["steps"]):
                    hidden = forward(tensors, pattern, cache, step["chosen"])

        for i in range(args.drafts):
            hidden = mtp(tensors, draft_cache, hidden, int(logits.argmax()))
            logits = logits_for(tensors, hidden)
            ids = np.argsort(-logits)[:10]
            print("draft", i + 1, ids.tolist(), logits[ids].tolist(), flush=True)


if __name__ == "__main__":
    main()
