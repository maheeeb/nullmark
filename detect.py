import argparse
import os
import pickle
import torch

from model import GPT, GPTConfig
from nullmark.detector import detect_red_green


def load_vocab_and_vocab_size(ckpt_path: str, meta_path: str | None, device: str):
    checkpoint = torch.load(ckpt_path, map_location=device)
    gptconf = GPTConfig(**checkpoint["model_args"])
    vocab_size = gptconf.vocab_size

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
    encode = lambda s: [stoi[c] for c in s if c in stoi]
    return encode, vocab_size


def main():
    parser = argparse.ArgumentParser(description="Check if text contains a Red-Green watermark.")
    parser.add_argument("--ckpt_path", default="checkpoints/ckpt.pt", help="Path to checkpoint file.")
    parser.add_argument("--meta_path", default=None, help="Optional path to meta.pkl.")
    parser.add_argument("--text", default=None, help="Candidate paragraph or FILE:path.txt")
    parser.add_argument("--key", required=True, help="Secret watermark key to test.")
    parser.add_argument("--context_len", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument(
        "--count_repeats",
        action="store_true",
        help="Score repeated (context, token) pairs every time (inflates z on repetitive text).",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.text is None:
        raw_text = input("Paste paragraph to check:\n")
    elif args.text.startswith("FILE:"):
        with open(args.text[5:], "r", encoding="utf-8") as f:
            raw_text = f.read()
    else:
        raw_text = args.text

    encode, vocab_size = load_vocab_and_vocab_size(args.ckpt_path, args.meta_path, args.device)
    token_ids = encode(raw_text)

    res = detect_red_green(
        token_ids=token_ids,
        vocab_size=vocab_size,
        key=args.key,
        context_len=args.context_len,
        gamma=args.gamma,
        alpha=args.alpha,
        ignore_repeats=not args.count_repeats,
    )

    verdict = "WATERMARKED" if res.is_watermarked else "NOT WATERMARKED"
    print(f"Verdict:     {verdict} (alpha={args.alpha})")
    print(f"Scored:      {res.num_scored} tokens")
    print(f"Green hits:  {res.green_hits}/{res.num_scored} ({res.green_rate:.1%})")
    print(f"z-score:     {res.z_score:.3f}")
    print(f"p-value:     {res.p_value:.3e}")


if __name__ == "__main__":
    main()
