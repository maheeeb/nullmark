"""Build the experiment dataset.

Outputs (under experiments/data/):
  human/NNN.txt           real Shakespeare: a held-out prompt + its true continuation
  unwatermarked/NNN.txt   model continuation of the same prompt, no watermark
  wm_d{delta}_g{gamma}/   model continuation with the Red-Green watermark
  manifest.jsonl          one row per sample with every setting used
  logprobs.npz            log p(char) under the unmodified model (T=1, no top-k),
                          per continuation character, for perplexity

Every condition uses the same 200 prompts and, per prompt, the same sampling seed,
so differences between conditions come from the watermark alone.

Run: uv run python experiments/generate_data.py
"""

import hashlib
import json
import pickle
import time
import urllib.request

import numpy as np
import torch

import config as C
from generate import load_checkpoint
from nullmark.key_rng import green_mask


def ensure_input() -> str:
    if not C.INPUT_PATH.exists():
        C.INPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {C.INPUT_URL}")
        urllib.request.urlretrieve(C.INPUT_URL, C.INPUT_PATH)
    raw = C.INPUT_PATH.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != C.INPUT_SHA256:
        raise SystemExit(f"input.txt checksum mismatch: {digest}")
    return raw.decode("utf-8")


def pick_passages(text: str) -> list[int]:
    """Non-overlapping passages from the validation split, each starting at a line start."""
    val_start = int(len(text) * (1 - C.VAL_FRACTION))
    span = C.PROMPT_CHARS + C.GEN_CHARS
    starts, i = [], val_start
    while True:
        i = text.find("\n", i) + 1  # next line start
        if i == 0 or i + span > len(text):
            break
        if text[i] != "\n":
            starts.append(i)
            i += span
    if len(starts) < C.N_PROMPTS:
        raise SystemExit(f"Only {len(starts)} passages available, need {C.N_PROMPTS}.")
    rng = np.random.default_rng(0)
    return sorted(rng.choice(starts, size=C.N_PROMPTS, replace=False).tolist())


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


@torch.no_grad()
def next_logits(model, tokens: np.ndarray, cur: int, device: str) -> np.ndarray:
    block = model.config.block_size
    ctx = torch.from_numpy(tokens[:, max(0, cur - block) : cur]).to(device)
    logits, _ = model(ctx)
    return logits[:, -1, :].float().cpu().numpy().astype(np.float64)


def generate_batch(model, prompt_ids: np.ndarray, delta: float, gamma: float, device: str):
    """Batched version of generate.generate_text: same top-k -> +delta -> /T -> sample order.

    Each row has its own NumPy generator seeded by its prompt index.
    Returns (tokens, logp_raw) where logp_raw is log p(chosen char) under the plain model.
    """
    B, P = prompt_ids.shape
    V = model.config.vocab_size
    tokens = np.zeros((B, P + C.GEN_CHARS), dtype=np.int64)
    tokens[:, :P] = prompt_ids
    logp_raw = np.zeros((B, C.GEN_CHARS), dtype=np.float32)
    rngs = [np.random.default_rng(seed) for seed in range(B)]
    rows = np.arange(B)

    for step in range(C.GEN_CHARS):
        cur = P + step
        logits = next_logits(model, tokens, cur, device)
        raw = log_softmax(logits)

        kth = np.sort(logits, axis=1)[:, -C.TOP_K][:, None]
        biased = np.where(logits < kth, -np.inf, logits)
        if delta > 0:
            for b in range(B):
                mask = green_mask(V, C.KEY, tokens[b, cur - C.CONTEXT_LEN : cur], gamma=gamma)
                biased[b, mask] += delta

        z = biased / C.TEMPERATURE
        z -= z.max(axis=1, keepdims=True)
        probs = np.exp(z)
        probs /= probs.sum(axis=1, keepdims=True)
        chosen = np.array([rngs[b].choice(V, p=probs[b]) for b in range(B)])

        tokens[:, cur] = chosen
        logp_raw[:, step] = raw[rows, chosen]
    return tokens, logp_raw


def score_batch(model, tokens: np.ndarray, P: int, device: str) -> np.ndarray:
    """log p(char) under the plain model for fixed text, using the same context window."""
    out = np.zeros((tokens.shape[0], tokens.shape[1] - P), dtype=np.float32)
    rows = np.arange(tokens.shape[0])
    for step in range(tokens.shape[1] - P):
        raw = log_softmax(next_logits(model, tokens, P + step, device))
        out[:, step] = raw[rows, tokens[:, P + step]]
    return out


def write_condition(name, tokens, decode, starts, extra, manifest):
    folder = C.DATA_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(tokens):
        sample_id = f"{i:03d}"
        path = folder / f"{sample_id}.txt"
        path.write_text(decode(row.tolist()), encoding="utf-8")
        manifest.append(
            {
                "sample_id": sample_id,
                "condition": name,
                "file": str(path.relative_to(C.EXP_DIR)),
                "prompt_chars": C.PROMPT_CHARS,
                "gen_chars": C.GEN_CHARS,
                "source_offset": starts[i],
                "seed": i,
                **extra,
            }
        )


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    text = ensure_input()
    model, encode, decode = load_checkpoint(str(C.CKPT_PATH), str(C.META_PATH), device)
    with open(C.META_PATH, "rb") as f:
        assert pickle.load(f)["vocab_size"] == model.config.vocab_size

    starts = pick_passages(text)
    span = C.PROMPT_CHARS + C.GEN_CHARS
    human = np.array([encode(text[s : s + span]) for s in starts], dtype=np.int64)
    prompts = human[:, : C.PROMPT_CHARS]

    manifest: list[dict] = []
    logprobs: dict[str, np.ndarray] = {}
    common = {"temperature": C.TEMPERATURE, "top_k": C.TOP_K, "context_len": C.CONTEXT_LEN, "device": device}

    t0 = time.time()
    write_condition("human", human, decode, starts, {"source": "human", "delta": None, "gamma": None, "key": None}, manifest)
    logprobs["human"] = score_batch(model, human, C.PROMPT_CHARS, device)
    print(f"human: scored in {time.time() - t0:.0f}s", flush=True)

    conditions = [("unwatermarked", 0.0, None)] + [
        (C.wm_condition(d, g), d, g) for g in C.GAMMAS for d in C.DELTAS
    ]
    for name, delta, gamma in conditions:
        t0 = time.time()
        tokens, lp = generate_batch(model, prompts, delta, gamma or 0.5, device)
        source = "watermarked" if delta > 0 else "unwatermarked"
        key = C.KEY if delta > 0 else None
        write_condition(name, tokens, decode, starts,
                        {"source": source, "delta": delta or None, "gamma": gamma, "key": key, **common}, manifest)
        logprobs[name] = lp
        print(f"{name}: generated in {time.time() - t0:.0f}s", flush=True)

    with open(C.DATA_DIR / "manifest.jsonl", "w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row) + "\n")
    np.savez_compressed(C.DATA_DIR / "logprobs.npz", **logprobs)
    print(f"Wrote {len(manifest)} samples to {C.DATA_DIR}")


if __name__ == "__main__":
    main()
