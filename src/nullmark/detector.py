from dataclasses import dataclass
import math
from scipy.stats import norm

from nullmark.key_rng import green_mask


@dataclass
class RedGreenDetectionResult:
    num_scored: int
    green_hits: int
    green_rate: float
    z_score: float
    p_value: float
    is_watermarked: bool


def detect_red_green(
    token_ids: list[int],
    vocab_size: int,
    key: str,
    context_len: int = 3,
    gamma: float = 0.5,
    alpha: float = 0.01,
    ignore_repeats: bool = True,
    skip_first: int = 0,
) -> RedGreenDetectionResult:
    """Test whether token_ids show significant Green-list alignment under key.

    With ignore_repeats=True (the default), each (context, token) pair is scored
    only the first time it appears. Repeats are not independent evidence: the same
    context always yields the same green list, so a repeated n-gram would otherwise
    count one coin flip many times and inflate the z-score.

    skip_first leaves the first N tokens unscored (e.g. a human-written prompt)
    while still using them as context for the tokens that follow.
    """
    if context_len < 1:
        raise ValueError("context_len must be at least 1.")
    if skip_first < 0:
        raise ValueError("skip_first must be non-negative.")
    if len(token_ids) <= context_len:
        raise ValueError("Not enough tokens to form a context window and next token.")

    seen_pairs: set[tuple[int, ...]] = set()
    hits = 0
    scored = 0

    for idx in range(max(context_len, skip_first), len(token_ids)):
        ctx = tuple(token_ids[idx - context_len : idx])
        target_token = token_ids[idx]
        if ignore_repeats:
            pair = ctx + (target_token,)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)

        if not (0 <= target_token < vocab_size):
            continue

        mask = green_mask(
            vocab_size=vocab_size,
            key=key,
            context_tokens=ctx,
            gamma=gamma,
        )
        scored += 1
        if bool(mask[target_token]):
            hits += 1

    if scored == 0:
        return RedGreenDetectionResult(
            num_scored=0,
            green_hits=0,
            green_rate=0.0,
            z_score=0.0,
            p_value=1.0,
            is_watermarked=False,
        )

    expected = scored * gamma
    std = math.sqrt(scored * gamma * (1.0 - gamma))
    z_score = (hits - expected) / std
    p_value = float(norm.sf(z_score))
    green_rate = hits / scored

    return RedGreenDetectionResult(
        num_scored=scored,
        green_hits=hits,
        green_rate=green_rate,
        z_score=float(z_score),
        p_value=p_value,
        is_watermarked=bool(p_value < alpha),
    )
