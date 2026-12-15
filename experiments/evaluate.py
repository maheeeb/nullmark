"""Score every sample in experiments/data/ with the real detector.

Outputs (under experiments/results/):
  scores.csv    one row per (sample, length, key, variant, edit rate) detection
  quality.csv   perplexity per sample and length (plain model, T=1, no top-k)
  summary.csv   flag rates with 95% Wilson intervals, mean/median z, per group
  key_sweep.csv false positive rate and mean z of the null texts under each of
                N_SWEEP_KEYS fixed keys (how much the result depends on the key)

Detection variants:
  main           repeats ignored, prompt skipped   (current detect.py with --prompt)
  count_repeats  repeats counted, prompt skipped   (ablation of the repeat fix)
  score_prompt   repeats ignored, prompt scored    (ablation of the prompt fix)

Run: uv run python experiments/evaluate.py
"""

import csv
import json
import math
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import config as C
from nullmark.detector import detect_red_green

VARIANTS = {
    "main": dict(ignore_repeats=True, skip_prompt=True),
    "count_repeats": dict(ignore_repeats=False, skip_prompt=True),
    "score_prompt": dict(ignore_repeats=True, skip_prompt=False),
}

with open(C.META_PATH, "rb") as _f:
    _META = pickle.load(_f)
STOI, VOCAB = _META["stoi"], _META["vocab_size"]


def encode(text: str) -> list[int]:
    return [STOI[c] for c in text if c in STOI]


def edit_attack(gen: list[int], rate: float, seed: int) -> list[int]:
    """Edit each character with probability `rate`: substitute, delete or insert (equally likely)."""
    if rate == 0:
        return list(gen)
    rng = np.random.default_rng(seed)
    out: list[int] = []
    for tok in gen:
        if rng.random() >= rate:
            out.append(tok)
            continue
        op = rng.integers(3)
        if op == 0:  # substitute with a different character
            out.append(int((tok + rng.integers(1, VOCAB)) % VOCAB))
        elif op == 2:  # insert a random character before this one
            out.extend([int(rng.integers(VOCAB)), tok])
        # op == 1: delete
    return out


def detect(tokens, prompt_len, key, gamma, variant):
    v = VARIANTS[variant]
    res = detect_red_green(
        token_ids=tokens,
        vocab_size=VOCAB,
        key=key,
        context_len=C.CONTEXT_LEN,
        gamma=gamma,
        alpha=C.ALPHA,
        ignore_repeats=v["ignore_repeats"],
        skip_first=prompt_len if v["skip_prompt"] else 0,
    )
    return res.num_scored, res.green_hits, res.z_score, res.p_value, res.is_watermarked


def score_sample(row: dict) -> list[dict]:
    text = (C.EXP_DIR / row["file"]).read_text(encoding="utf-8")
    tokens = encode(text)
    P = row["prompt_chars"]
    prompt, gen = tokens[:P], tokens[P:]
    sid = row["sample_id"]
    base = {k: row[k] for k in ("sample_id", "condition", "source", "delta")}

    # Watermarked samples are tested at the gamma they were made with.
    # Null samples (human, unwatermarked) are tested at every gamma we use.
    gammas = [row["gamma"]] if row["source"] == "watermarked" else C.GAMMAS
    out = []

    def add(length, key_type, gamma, variant, edit_rate, toks):
        key = C.KEY if key_type == "right" else C.wrong_key(sid)
        n, hits, z, p, flagged = detect(toks, P, key, gamma, variant)
        out.append({**base, "gamma": gamma, "length": length, "key": key_type, "variant": variant,
                    "edit_rate": edit_rate, "num_scored": n, "green_hits": hits,
                    "z": round(z, 5), "p": p, "flagged": int(flagged)})

    for gamma in gammas:
        for L in C.LENGTHS:
            for variant in VARIANTS:
                add(L, "right", gamma, variant, 0.0, prompt + gen[:L])
                if row["source"] == "watermarked":
                    add(L, "wrong", gamma, variant, 0.0, prompt + gen[:L])
        if row["source"] != "human" and gamma == C.MAIN_GAMMA:
            L = C.ROBUSTNESS_LENGTH
            for rate in C.EDIT_RATES[1:]:
                seed = int(sid) * 1000 + int(round(rate * 100))
                add(L, "right", gamma, "main", rate, prompt + edit_attack(gen[:L], rate, seed))
    return out


def sweep_sample(row: dict) -> list[dict]:
    """Score one null text under every sweep key (main variant, ROBUSTNESS_LENGTH chars)."""
    tokens = encode((C.EXP_DIR / row["file"]).read_text(encoding="utf-8"))
    P, L = row["prompt_chars"], C.ROBUSTNESS_LENGTH
    out = []
    for i in range(C.N_SWEEP_KEYS):
        n, hits, z, p, flagged = detect(tokens[: P + L], P, C.sweep_key(i), C.MAIN_GAMMA, "main")
        out.append({"key_index": i, "source": row["source"], "sample_id": row["sample_id"],
                    "z": z, "flagged": int(flagged)})
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def summarize(scores: list[dict]) -> list[dict]:
    keys = ("condition", "source", "delta", "gamma", "length", "key", "variant", "edit_rate")
    groups: dict[tuple, list[dict]] = {}
    for r in scores:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    rows = []
    for g, rs in groups.items():
        n, k = len(rs), sum(r["flagged"] for r in rs)
        lo, hi = wilson(k, n)
        zs = np.array([r["z"] for r in rs])
        rows.append({**dict(zip(keys, g)), "n": n, "flagged": k, "flag_rate": k / n,
                     "ci_low": lo, "ci_high": hi, "mean_z": float(zs.mean()),
                     "median_z": float(np.median(zs)),
                     "mean_scored": float(np.mean([r["num_scored"] for r in rs]))})
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    manifest = [json.loads(l) for l in open(C.DATA_DIR / "manifest.jsonl", encoding="utf-8")]
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    workers = os.cpu_count() or 4
    with ProcessPoolExecutor(max_workers=workers) as pool:
        scores = [r for rows in pool.map(score_sample, manifest, chunksize=8) for r in rows]
    write_csv(C.RESULTS_DIR / "scores.csv", scores)
    write_csv(C.RESULTS_DIR / "summary.csv", summarize(scores))

    nulls = [r for r in manifest if r["source"] in ("human", "unwatermarked")]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        sweep = [r for rows in pool.map(sweep_sample, nulls, chunksize=4) for r in rows]
    per_key = {}
    for r in sweep:
        per_key.setdefault((r["key_index"], r["source"]), []).append(r)
    write_csv(C.RESULTS_DIR / "key_sweep.csv", [
        {"key": C.sweep_key(i), "source": src, "n": len(rs),
         "flag_rate": sum(r["flagged"] for r in rs) / len(rs),
         "mean_z": float(np.mean([r["z"] for r in rs]))}
        for (i, src), rs in sorted(per_key.items())
    ])

    lp = np.load(C.DATA_DIR / "logprobs.npz")
    quality = []
    for row in manifest:
        arr = lp[row["condition"]][int(row["sample_id"])]
        for L in C.LENGTHS:
            quality.append({"sample_id": row["sample_id"], "condition": row["condition"],
                            "source": row["source"], "delta": row["delta"], "gamma": row["gamma"],
                            "length": L, "ppl": float(np.exp(-arr[:L].mean()))})
    write_csv(C.RESULTS_DIR / "quality.csv", quality)
    print(f"{len(scores)} detections, {len(quality)} perplexity rows -> {C.RESULTS_DIR}")


if __name__ == "__main__":
    main()
