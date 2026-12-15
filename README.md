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

This creates `.venv/` and installs `nullmark` (editable) along with torch, numpy, scipy and pytest.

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
```

## Status

Red-Green (KGW-style) watermarking and detection work end to end. SynthID-style tournament sampling is started (`g_scores`) but not wired in yet.
