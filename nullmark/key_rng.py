import hashlib
import hmac
import numpy as np


def make_rng(
    key: str,
    context_tokens: list[int] | tuple[int, ...],
    layer_idx: int = 0,
) -> np.random.Generator:
    
    """Create a deterministic NumPy Generator from secret key, context, and layer."""

    ctx_bytes = ",".join(str(int(t)) for t in context_tokens).encode("utf-8")
    msg = f"layer={layer_idx}|ctx=".encode("utf-8") + ctx_bytes
    digest = hmac.new(key.encode("utf-8"), msg, hashlib.sha256).digest()

    # Convert first 16 bytes into a 128-bit integer seed for PCG64
    seed = int.from_bytes(digest[:16], byteorder="big", signed=False)
    return np.random.default_rng(seed)

# for simple red-green list
def green_mask(
    vocab_size: int,
    key: str,
    context_tokens: list[int] | tuple[int, ...],
    gamma: float = 0.5,
    layer_idx: int = 0,
) -> np.ndarray:
    
    """Return a boolean mask of length vocab_size where True = Green token."""

    if not 0.0 < gamma < 1.0:
        raise ValueError("gamma must be strictly between 0 and 1.")
    rng = make_rng(key=key, context_tokens=context_tokens, layer_idx=layer_idx)
    scores = rng.random(vocab_size)
    return scores < gamma

# for synthID
def g_scores(
    vocab_size: int,
    key: str,
    context_tokens: list[int] | tuple[int, ...],
    num_layers: int = 3,
) -> np.ndarray:
    
    """Return (num_layers, vocab_size) uniform pseudorandom g-values in [0, 1)."""

    if num_layers < 1:
        raise ValueError("num_layers must be at least 1.")
    out = np.empty((num_layers, vocab_size), dtype=np.float64)
    for layer_idx in range(num_layers):
        rng = make_rng(key=key, context_tokens=context_tokens, layer_idx=layer_idx)
        out[layer_idx] = rng.random(vocab_size)
    return out
