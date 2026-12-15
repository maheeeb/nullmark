import numpy as np
import pytest
import torch

from nullmark.detector import detect_red_green
from nullmark.key_rng import g_scores, green_mask
from nullmark.samplers import apply_red_green_bias, sample_next_token_red_green

VOCAB = 65
KEY = "test-key"
CTX_LEN = 3


def _watermarked_tokens(n: int, key: str = KEY, seed: int = 0) -> list[int]:
    """Build a sequence where every token after the first CTX_LEN is green under key."""
    rng = np.random.default_rng(seed)
    tokens = list(rng.integers(0, VOCAB, size=CTX_LEN))
    while len(tokens) < n:
        mask = green_mask(VOCAB, key, tokens[-CTX_LEN:])
        tokens.append(int(rng.choice(np.flatnonzero(mask))))
    return tokens


def test_green_mask_is_deterministic():
    a = green_mask(VOCAB, KEY, [1, 2, 3])
    b = green_mask(VOCAB, KEY, [1, 2, 3])
    assert np.array_equal(a, b)


def test_green_mask_depends_on_key_and_context():
    base = green_mask(VOCAB, KEY, [1, 2, 3])
    assert not np.array_equal(base, green_mask(VOCAB, "other-key", [1, 2, 3]))
    assert not np.array_equal(base, green_mask(VOCAB, KEY, [1, 2, 4]))


def test_green_mask_fraction_tracks_gamma():
    fractions = [green_mask(VOCAB, KEY, [i, i + 1, i + 2], gamma=0.25).mean() for i in range(200)]
    assert abs(np.mean(fractions) - 0.25) < 0.03


@pytest.mark.parametrize("gamma", [0.0, 1.0, -0.1])
def test_green_mask_rejects_bad_gamma(gamma):
    with pytest.raises(ValueError):
        green_mask(VOCAB, KEY, [1, 2, 3], gamma=gamma)


def test_g_scores_shape_and_range():
    g = g_scores(VOCAB, KEY, [1, 2, 3], num_layers=3)
    assert g.shape == (3, VOCAB)
    assert ((g >= 0) & (g < 1)).all()


def test_bias_only_touches_green_tokens():
    logits = torch.zeros(VOCAB)
    mask = green_mask(VOCAB, KEY, [1, 2, 3])
    biased = apply_red_green_bias(logits, mask, delta=2.0)
    assert torch.all(biased[torch.as_tensor(mask)] == 2.0)
    assert torch.all(biased[torch.as_tensor(~mask)] == 0.0)
    assert torch.all(logits == 0.0)  # input not mutated


def test_greedy_sampling_picks_green_on_flat_logits():
    mask = green_mask(VOCAB, KEY, [1, 2, 3])
    token = sample_next_token_red_green(torch.zeros(VOCAB), mask, delta=2.0, temperature=0.0)
    assert mask[token]


def test_detects_watermarked_sequence():
    res = detect_red_green(_watermarked_tokens(200), VOCAB, KEY, context_len=CTX_LEN)
    assert res.is_watermarked
    assert res.green_rate == 1.0


def test_wrong_key_does_not_detect():
    res = detect_red_green(_watermarked_tokens(200), VOCAB, "wrong-key", context_len=CTX_LEN)
    assert not res.is_watermarked


def test_random_tokens_not_detected():
    tokens = list(np.random.default_rng(42).integers(0, VOCAB, size=200))
    res = detect_red_green(tokens, VOCAB, KEY, context_len=CTX_LEN)
    assert not res.is_watermarked


def test_too_short_input_raises():
    with pytest.raises(ValueError):
        detect_red_green([1, 2, 3], VOCAB, KEY, context_len=CTX_LEN)


def test_repeated_pairs_scored_once_by_default():
    # windows: (1,2,3)->4, (2,3,4)->1, (3,4,1)->2, (4,1,2)->3, (1,2,3)->4 [repeat], (2,3,4)->9
    tokens = [1, 2, 3, 4, 1, 2, 3, 4, 9]
    assert detect_red_green(tokens, VOCAB, KEY, context_len=CTX_LEN).num_scored == 5
    assert detect_red_green(tokens, VOCAB, KEY, context_len=CTX_LEN, ignore_repeats=False).num_scored == 6


def test_same_context_different_token_still_scored():
    # (1,2,3)->4 and (1,2,3)->5 share a context but are independent draws from its green list
    tokens = [1, 2, 3, 4, 0, 1, 2, 3, 5]
    res = detect_red_green(tokens, VOCAB, KEY, context_len=CTX_LEN)
    assert res.num_scored == 6


def test_repetitive_text_does_not_fake_a_watermark():
    # A run of one character c that is green after (c, c, c): every window is identical,
    # so counting repeats turns a single green draw into a "perfect" watermark.
    c = next(t for t in range(VOCAB) if green_mask(VOCAB, KEY, [t] * CTX_LEN)[t])
    tokens = [c] * 200
    assert detect_red_green(tokens, VOCAB, KEY, context_len=CTX_LEN, ignore_repeats=False).is_watermarked
    assert not detect_red_green(tokens, VOCAB, KEY, context_len=CTX_LEN).is_watermarked


def _continue_watermarked(prefix: list[int], n_new: int, seed: int = 0) -> list[int]:
    """Append n_new tokens to prefix, each green given the CTX_LEN tokens before it."""
    rng = np.random.default_rng(seed)
    tokens = list(prefix)
    for _ in range(n_new):
        mask = green_mask(VOCAB, KEY, tokens[-CTX_LEN:])
        tokens.append(int(rng.choice(np.flatnonzero(mask))))
    return tokens


def test_skip_first_leaves_prompt_unscored():
    prompt = [int(t) for t in np.random.default_rng(7).integers(0, VOCAB, size=12)]
    tokens = _continue_watermarked(prompt, 40)
    res = detect_red_green(tokens, VOCAB, KEY, context_len=CTX_LEN, skip_first=len(prompt))
    # Every generated token is scored (no prompt token is), and each one is green
    # only if the prompt's tail was used as context for the first few.
    assert res.num_scored == 40
    assert res.green_rate == 1.0


def test_skip_first_shorter_than_context_changes_nothing():
    tokens = _watermarked_tokens(50)
    full = detect_red_green(tokens, VOCAB, KEY, context_len=CTX_LEN)
    skipped = detect_red_green(tokens, VOCAB, KEY, context_len=CTX_LEN, skip_first=2)
    assert full == skipped


def test_skip_first_rejects_negative():
    with pytest.raises(ValueError):
        detect_red_green(_watermarked_tokens(10), VOCAB, KEY, context_len=CTX_LEN, skip_first=-1)
