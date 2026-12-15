import numpy as np
import torch


def apply_red_green_bias(
    logits: torch.Tensor,
    green_mask_bool: np.ndarray,
    delta: float = 1.5,
) -> torch.Tensor:
    """Return a cloned logits tensor with +delta added to Green token indices."""
    biased = logits.clone()
    mask_tensor = torch.as_tensor(green_mask_bool, device=logits.device, dtype=torch.bool)
    biased[mask_tensor] = biased[mask_tensor] + delta
    return biased


def sample_next_token_red_green(
    logits: torch.Tensor,
    green_mask_bool: np.ndarray,
    delta: float = 1.5,
    temperature: float = 1.0,
    rng: np.random.Generator | None = None,
) -> int:
    """Apply Red-Green logit bias and sample one next token ID."""
    biased = apply_red_green_bias(logits=logits, green_mask_bool=green_mask_bool, delta=delta)
    if temperature <= 0.0:
        return int(torch.argmax(biased).item())

    probs = torch.softmax(biased / temperature, dim=-1).detach().cpu().numpy()
    probs = probs / probs.sum()
    gen = rng if rng is not None else np.random.default_rng()
    return int(gen.choice(len(probs), p=probs))
