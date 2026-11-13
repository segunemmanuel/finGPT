"""
Inspect a checkpoint and tokenizer (replaces the old debug.py / test.py).

    python scripts/inspect_checkpoint.py
    python scripts/inspect_checkpoint.py --checkpoint checkpoints/final.pt --text "revenue increased"
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference import DEFAULT_CHECKPOINT, DEFAULT_TOKENIZER, load  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    p.add_argument("--text", default="Revenue increased 12% year-over-year.")
    args = p.parse_args()

    model, tok = load(args.checkpoint, args.tokenizer)
    print(f"\nConfig: {model.config}")
    print(f"Parameters: {model.num_parameters():,}\n")

    print("=== WEIGHT STATS ===")
    for name, w in model.state_dict().items():
        if name in ("token_emb.weight", "blocks.0.attn.qkv.weight", "lm_head.weight"):
            print(f"{name:28s} shape={tuple(w.shape)} mean={w.mean():+.4f} std={w.std():.4f}")

    print("\n=== TOKENIZER ===")
    ids = tok.encode(args.text)
    print(f"Text:    {args.text!r}")
    print(f"Tokens:  {[tok.id_to_token(i) for i in ids]}")
    print(f"Decoded: {tok.decode(ids)!r}")
    print(f"First merges: {tok.merges[:10]}")
    print(f"Last merges:  {tok.merges[-10:]}")


if __name__ == "__main__":
    main()
