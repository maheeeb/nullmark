import argparse
import os
import pickle
import numpy as np
import torch

from model import GPT, GPTConfig
from nullmark.key_rng import green_mask
from nullmark.samplers import sample_next_token_red_green


def load_checkpoint(ckpt_path: str, meta_path: str | None, device: str):
    checkpoint = torch.load(ckpt_path, map_location=device)
    gptconf = GPTConfig(**checkpoint["model_args"])
    model = GPT(gptconf)

    state_dict = checkpoint["model"]
    unwanted_prefix = "_orig_mod."
    for k in list(state_dict.keys()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)

    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)

    resolved_meta = meta_path
    if resolved_meta is None:
        ckpt_dir_meta = os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), "meta.pkl")
        if os.path.exists(ckpt_dir_meta):
            resolved_meta = ckpt_dir_meta
        elif os.path.exists("checkpoints/meta.pkl"):
            resolved_meta = "checkpoints/meta.pkl"

    if resolved_meta is None or not os.path.exists(resolved_meta):
        raise FileNotFoundError(
            "Could not find meta.pkl. Copy meta.pkl to checkpoints/meta.pkl or pass --meta_path."
        )

    with open(resolved_meta, "rb") as f:
        meta = pickle.load(f)

    stoi = meta["stoi"]
    itos = meta["itos"]
    encode = lambda s: [stoi[c] for c in s if c in stoi]
    decode = lambda ids: "".join([itos[i] for i in ids])
    return model, encode, decode


@torch.no_grad()
def generate_text(
    model,
    encode,
    decode,
    prompt: str,
    max_new_tokens: int,
    device: str,
    temperature: float = 0.8,
    top_k: int | None = 50,
    watermark: bool = False,
    key: str = "nullmark-secret-01",
    context_len: int = 3,
    gamma: float = 0.5,
    delta: float = 2.0,
    seed: int = 1337,
) -> str:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    prompt_ids = encode(prompt) if prompt else [0]
    tokens = list(prompt_ids)
    vocab_size = model.config.vocab_size
    block_size = model.config.block_size

    for _ in range(max_new_tokens):
        idx_cond = torch.tensor([tokens[-block_size:]], dtype=torch.long, device=device)
        logits, _ = model(idx_cond)
        next_logits = logits[0, -1, :]

        if top_k is not None and top_k > 0:
            v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            next_logits = next_logits.clone()
            next_logits[next_logits < v[-1]] = -float("Inf")

        if watermark and len(tokens) >= context_len:
            ctx = tokens[-context_len:]
            mask = green_mask(
                vocab_size=vocab_size,
                key=key,
                context_tokens=ctx,
                gamma=gamma,
            )
            next_token = sample_next_token_red_green(
                logits=next_logits,
                green_mask_bool=mask,
                delta=delta,
                temperature=temperature,
                rng=rng,
            )
        else:
            if temperature <= 0.0:
                next_token = int(torch.argmax(next_logits).item())
            else:
                probs = torch.softmax(next_logits / temperature, dim=-1).detach().cpu().numpy()
                probs = probs / probs.sum()
                next_token = int(rng.choice(len(probs), p=probs))

        tokens.append(next_token)

    return decode(tokens)


def main():
    parser = argparse.ArgumentParser(description="Generate text with optional Red-Green watermark.")
    parser.add_argument("--ckpt_path", default="checkpoints/ckpt.pt", help="Path to checkpoint file.")
    parser.add_argument("--meta_path", default=None, help="Optional path to meta.pkl.")
    parser.add_argument("--start", default="Good Evening", help="Prompt text or FILE:path.txt")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--watermark", action="store_true")
    parser.add_argument("--key", default="nullmark-secret-01")
    parser.add_argument("--context_len", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--delta", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    prompt = args.start
    if prompt.startswith("FILE:"):
        with open(prompt[5:], "r", encoding="utf-8") as f:
            prompt = f.read()

    model, encode, decode = load_checkpoint(args.ckpt_path, args.meta_path, args.device)
    output = generate_text(
        model=model,
        encode=encode,
        decode=decode,
        prompt=prompt,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        temperature=args.temperature,
        top_k=args.top_k,
        watermark=args.watermark,
        key=args.key,
        context_len=args.context_len,
        gamma=args.gamma,
        delta=args.delta,
        seed=args.seed,
    )
    print(output)


if __name__ == "__main__":
    main()
