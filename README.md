# Nullmark

A small playground for testing watermarks in AI-generated text.

## Purpose

It focuses on understanding how watermark is implemented during the generation of text from AI models. It is not scalable and only focused for educational purposes only.

## Planned experiments

- Generate text with NanoGPT.
- Apply text watermarking techniques.
- Measure watermark detectability.
- Evaluate text quality and generation diversity.
- Test robustness against edits and paraphrasing.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13 (uv will fetch it if missing).

```bash
uv sync
```

This creates `.venv/` and installs `nullmark` (editable) along with torch, numpy, scipy and pytest. Add `--group experiments` to also install matplotlib for the experiment plots.

The repo ships a small character-level NanoGPT checkpoint in `checkpoints/` (`ckpt.pt` + `meta.pkl`), so no training is needed to start.

## Usage

Generate text with the Red-Green watermark:

```bash
uv run python generate.py --watermark --max_new_tokens 300 > out.txt
```

Check a text for the watermark (the key must match the one used to generate):

```bash
uv run python detect.py --key nullmark-secret-01 --text FILE:out.txt --prompt "Good Evening"
```

`--prompt` tells the detector which leading text was written by a person. It is used as context but not scored, since only the generated part carries the watermark. Leave it out to score the whole text.

Useful knobs (both scripts): `--key`, `--context_len`, `--gamma`. Generation also takes `--delta`, `--temperature`, `--top_k`, `--seed`; detection takes `--alpha` and `--count_repeats` (by default, repeated context + character pairs are scored once). Run either script with `--help` for the full list.

## Tests

```bash
uv run pytest
```

## Results

Red-Green watermark on the bundled NanoGPT checkpoint: 200 held-out Shakespeare prompts per condition, α = 0.01, 95% Wilson intervals. Method, data and full tables are in [experiments/](experiments/README.md).

**Detection at the default setting (δ = 2, γ = 0.5).** The first column is the share of watermarked texts caught. The other three are false alarms on text that doesn't carry our watermark.

| Generated chars | Watermarked, right key | Unwatermarked model text | Human text | Watermarked, wrong key |
|---|---|---|---|---|
| 25 | 76.0% [69.6, 81.4] | 1.5% [0.5, 4.3] | 0.0% [0.0, 1.9] | 1.0% [0.3, 3.6] |
| 50 | 98.0% [95.0, 99.2] | 2.0% [0.8, 5.0] | 1.5% [0.5, 4.3] | 1.0% [0.3, 3.6] |
| 100 | 100.0% [98.1, 100] | 1.0% [0.3, 3.6] | 1.5% [0.5, 4.3] | 1.0% [0.3, 3.6] |
| 200 | 100.0% [98.1, 100] | 2.0% [0.8, 5.0] | 2.0% [0.8, 5.0] | 1.0% [0.3, 3.6] |
| 400 | 100.0% [98.1, 100] | 1.5% [0.5, 4.3] | 3.0% [1.4, 6.4] | 2.5% [1.1, 5.7] |

![z-score distributions](experiments/results/figures/z_distributions.png)

![Detection rate vs length](experiments/results/figures/detection_vs_length.png)

**Key findings**

- **Catches watermarked text quickly.** At δ = 2, 98% of samples are caught from 50 generated characters and all of them from 100. A weaker δ = 1 still reaches 100% at 200 characters.
- **Costs some quality.** Perplexity under the plain model rises 5% at δ = 1, 18% at δ = 2 and 59% at δ = 4.
- **Survives moderate editing.** At δ = 2, detection holds at 100% with 10% of characters randomly edited and 92% at 20%, then drops to 48% at 30%.
- **False alarms depend on the key.** With this repo's key, about 2% of human and unwatermarked texts are flagged instead of the promised 1%. Across 100 keys the average is 0.85–1.00%, so the test is calibrated on average. But common character pairs appear in every text, so any single fixed key shifts all texts' scores together, and individual keys range from 0% to 3%.

<p>
<img src="experiments/results/figures/quality_tradeoff.png" width="49%" alt="Detection strength vs perplexity">
<img src="experiments/results/figures/robustness.png" width="49%" alt="Detection vs character edits">
</p>

![False positive rate across 100 keys](experiments/results/figures/key_variation.png)

**Limitations.**

- The checkpoint is weak: 1,000 training iterations, validation loss 1.92, character-level with 65 symbols.
- Perplexity is measured by the same model that generated the text.
- Random character edits are a much weaker attack than real paraphrasing.

## Layout

```
src/nullmark/      watermark library
  key_rng.py       keyed PRNG, green lists, SynthID g-values
  samplers.py      Red-Green logit bias + sampling
  detector.py      z-test detector
model.py           NanoGPT model definition
generate.py        CLI: generate (optionally watermarked) text
detect.py          CLI: test text for the watermark
checkpoints/       char-level NanoGPT checkpoint + vocab
tests/             unit tests (no checkpoint needed)
experiments/       evaluation: data, scripts, results and figures
```

## Status

Red-Green (KGW-style) watermarking and detection work end to end and are evaluated in [experiments/](experiments/README.md). SynthID-style tournament sampling is started (`g_scores`) but not wired in yet.
