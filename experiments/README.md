# Red-Green watermark experiments

How well does the current Red-Green setup work? This folder holds the data, the code that produced it, and every result, including the ones that don't look good.

## Reproduce

```bash
uv sync --group experiments
uv run python experiments/generate_data.py                       # ~15 min on an Apple M4 (MPS)
uv run python experiments/evaluate.py                            # ~1 min, uses all CPU cores
uv run --group experiments python experiments/plot.py            # figures + summary.md
```

All parameters live in [config.py](config.py). Seeds are fixed, so a re-run gives the same text and the same numbers on the same hardware. GPU and CPU float math can differ slightly, which can change individual sampled characters.

## Questions

1. **Detection.** How often is watermarked text flagged at α = 0.01, and how does that depend on length?
2. **False alarms.** How often is text *without* our watermark flagged? Three kinds of null text: the same model generating without the watermark, real Shakespeare, and watermarked text tested with the wrong key.
3. **Strength vs quality.** What does each δ / γ setting cost in perplexity?
4. **Robustness.** How much random character editing does the watermark survive?
5. **Ablations.** What did the two detector fixes (ignoring repeated pairs, skipping the prompt) actually change?

## Data ([data/](data/))

| Folder | What it is | Samples |
|---|---|---|
| `human/` | Real Shakespeare: a 40-char prompt + its true 400-char continuation | 200 |
| `unwatermarked/` | The model continuing the same 40-char prompts, no watermark | 200 |
| `wm_d{δ}_g{γ}/` | The model with the watermark, δ ∈ {0.5, 1, 2, 4} × γ ∈ {0.25, 0.5} | 8 × 200 |

Each `.txt` file is the prompt followed by the continuation, exactly what `generate.py` would print. [`manifest.jsonl`](data/manifest.jsonl) records every setting per sample, and `logprobs.npz` stores the log-probability the plain model gives each continuation character (used for perplexity).

Design choices:

- **Held-out prompts.** Prompts come from the last 10% of Tiny Shakespeare, which nanoGPT does not train on. The 200 passages don't overlap and each starts at a line start. The raw `input.txt` is not committed. `generate_data.py` downloads it from the URL nanoGPT uses and checks its SHA-256.
- **Paired design.** Every condition uses the same 200 prompts and, per prompt, the same sampling seed. Differences between conditions therefore come from the watermark, not from different prompts.
- **Fixed prompt length** (40 chars), so prompts batch without padding. The batched generator was checked to produce character-identical output to `generate.py` for the same prompt and seed.
- **One length, many cuts.** Text is generated once at 400 characters, and shorter lengths are prefixes of it.
- **Settings.** Sampling uses the repo defaults: temperature 0.8, top-k 50, context length 3, key `nullmark-secret-01`.

## Evaluation

[evaluate.py](evaluate.py) scores every sample with the real `detect_red_green` from `src/nullmark`, not a reimplementation, at 25, 50, 100, 200 and 400 generated characters:

- **Detector variants.** `main` is the current default: repeats ignored, prompt skipped. `count_repeats` and `score_prompt` each undo one fix.
- **Wrong key.** Each watermarked sample is also tested with its own wrong key (`wrong-key-{id}`), so the wrong-key null isn't one lucky or unlucky key.
- **Null texts.** Human and unwatermarked texts are tested at both γ values.
- **Edit attack.** Each generated character (prompt left intact) is changed with probability r ∈ {5, 10, 20, 30}%. The change is a substitution, deletion or insertion, chosen with equal chance, using a fixed seed per sample and rate.
- **Key sweep.** The 400 null texts are also scored under 100 other fixed keys, to measure how much the false-alarm rate depends on the key.
- **Perplexity.** Computed under the same model without top-k or temperature, over the first 200 continuation characters.
- **Uncertainty.** Every flag rate carries a 95% Wilson interval.

## Results ([results/](results/))

Full tables: [results/summary.md](results/summary.md). Raw per-detection rows: `scores.csv`. Per-key sweep: `key_sweep.csv`. Perplexity: `quality.csv`. Figures are in `results/figures/` as PDF (vector, for papers) and PNG.

### What works

- **Detection is strong at the default setting.** At δ = 2, γ = 0.5, 76% of samples are caught from just 25 generated characters, 98% from 50, and 100% from 100 onward. The median z at 200 characters is 8.1, against a cutoff of 2.33. ROC AUC against unwatermarked text is 0.982 at 25 characters and 1.000 from 100.
- **Weak watermarks need length.** δ = 0.5 catches only 58% at 200 characters and 94% at 400. δ = 1 reaches 100% at 200.
- **Moderate editing doesn't remove it.** At δ = 2, detection stays at 100% with 10% of characters edited, drops to 92% at 20%, and to 48% at 30%. δ = 4 still catches 82% at 30%.
- **Skipping the prompt matters for short text.** At 50 characters, scoring the prompt drops detection from 98.0% to 85.5%.

### What doesn't, or isn't proven

- **False alarms with the repo's key run at about 2%, not the promised 1%.** Under `nullmark-secret-01`, 1.0–3.0% of unwatermarked and human texts are flagged at 50–400 characters (most Wilson intervals still include 1%). The cause is the key, not the test. Common character pairs (" th"→e and so on) appear in every text, so one fixed key's green/red choice on them shifts *all* texts' z-scores together. The mean null z under our key is +0.27, where it should be 0.
  - Averaged over 100 keys, the false-alarm rate is 0.85% (unwatermarked) and 1.00% (human), so the test is calibrated on average.
  - Individual keys range from 0% to 3% (5th–95th percentile), and 12–13% of keys exceed 2α. Binomial noise with 200 texts would put only about 5% of keys there.
  - The wrong-key null uses a different key per text, which averages this out. That is why it sits at 1.0%.

  Choose the key with this in mind. Each key's real false-alarm rate can be measured on known human text before you trust it.
- **The repeat fix had a small, uncertain effect here.** At 200 characters, ignoring repeats lowered false alarms from 3.5% to 2.0% (unwatermarked) and from 3.0% to 2.0% (human), and detection was unchanged. With 200 samples the intervals overlap, so this experiment does not prove the fix. The calibration figure shows the same direction at most α.
- **The watermark costs quality.** Perplexity rises from 4.25 with no watermark to 4.47 at δ = 1 (+5%), 5.03 at δ = 2 (+18%), and 6.77 at δ = 4 (+59%). γ = 0.25 detects more strongly at the same δ but costs more quality: δ = 4, γ = 0.25 reaches perplexity 8.67.

### Limitations

- **Weak model.** The checkpoint was trained for only 1,000 iterations (validation loss 1.92, 3.2M parameters, context window 128). Its text is not fluent, and real Shakespeare scores *higher* perplexity (6.82) than its own unwatermarked output (4.25).
- **Perplexity is judged by the same model** that generated the text. It measures drift from the model's own distribution, not human-judged quality.
- **Random edits are not paraphrasing.** A paraphrase that keeps the meaning and changes most n-grams would likely do more damage. That needs a second, stronger model, which this repo doesn't have.
- **Character-level vocabulary** (65 symbols). Results don't transfer directly to word-piece LLMs.
- **Sample size.** 200 samples per cell gives intervals of roughly ±3–7 points. One temperature (0.8), one top-k (50) and one context length (3) were tested.
