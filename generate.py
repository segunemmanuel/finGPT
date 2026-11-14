"""
Generate text from a trained FinanceGPT.

    python generate.py --prompt "Revenue for the quarter increased" --max_tokens 100
    python generate.py                       # interactive mode
"""

import argparse

from src.inference import DEFAULT_CHECKPOINT, DEFAULT_TOKENIZER, generate_text, load


def main() -> None:
    p = argparse.ArgumentParser(description="FinanceGPT text generation")
    p.add_argument("--prompt", help="prompt text; omit for interactive mode")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    p.add_argument("--max_tokens", "--max-tokens", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.7, help="0 = greedy")
    p.add_argument("--top_k", "--top-k", type=int, default=20)
    p.add_argument("--top_p", "--top-p", type=float, default=0.95)
    p.add_argument("--repetition_penalty", "--repetition-penalty", type=float, default=1.1)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    model, tokenizer = load(args.checkpoint, args.tokenizer, args.device)
    print(f"Model loaded: {model.num_parameters():,} parameters")

    def run(prompt: str) -> str:
        return generate_text(model, tokenizer, prompt, max_new_tokens=args.max_tokens,
                             temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                             repetition_penalty=args.repetition_penalty, seed=args.seed)

    if args.prompt:
        print(run(args.prompt))
        return

    print("\nFinanceGPT ready. Type a prompt (Ctrl-D or 'quit' to exit).\n")
    while True:
        try:
            prompt = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.lower() in {"quit", "exit"}:
            break
        if prompt:
            print(run(prompt) + "\n")


if __name__ == "__main__":
    main()
