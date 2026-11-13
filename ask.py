"""
Ask questions about an SEC filing.

    python ask.py --ticker AAPL --question "What drove the change in net sales?"
    python ask.py --ticker JPM --form 10-Q          # interactive
    python ask.py --file path/to/filing.htm --no-model

The extractive answer quotes the filing directly. The generated answer comes
from FinanceGPT reading the retrieved passages; at this model size, treat it
as a demo and check it against the sources.
"""

import argparse
import textwrap

from src.inference import DEFAULT_CHECKPOINT, DEFAULT_TOKENIZER, load
from src.rag import FilingIndex, answer


def show(result: dict, show_sources: bool) -> None:
    wrap = lambda t: textwrap.fill(t, width=100, initial_indent="  ", subsequent_indent="  ")
    print(f"\nFrom the filing ({result['title']}):\n{wrap(result['extractive'])}")
    if result["generated"] is not None:
        print(f"\nFinanceGPT:\n{wrap(result['generated'] or '(no output)')}")
    if show_sources:
        print("\nSources:")
        for i, s in enumerate(result["sources"], 1):
            print(f"  [{i}] {s['section'] or 'n/a'} (score {s['score']})")
            print(textwrap.fill(s["text"][:400] + "...", width=100, initial_indent="      ",
                                subsequent_indent="      "))
    print()


def main() -> None:
    p = argparse.ArgumentParser(description="Question answering over SEC filings")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--ticker", help="e.g. AAPL; the most recent filing is downloaded")
    src.add_argument("--file", help="a local filing (HTML or text)")
    p.add_argument("--form", default="10-K", help="10-K or 10-Q (with --ticker)")
    p.add_argument("--question", help="omit for interactive mode")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    p.add_argument("--no-model", action="store_true", help="retrieval + extractive answer only")
    p.add_argument("--top-k-passages", type=int, default=4)
    p.add_argument("--sources", action="store_true", help="print retrieved passages")
    p.add_argument("--data-dir", default="./data/raw")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()

    if args.ticker:
        print(f"Fetching the latest {args.form} for {args.ticker.upper()}...")
        index = FilingIndex.from_ticker(args.ticker, args.form, args.data_dir, args.offline)
    else:
        index = FilingIndex.from_file(args.file)
    print(f"Indexed {index.title}: {len(index.passages)} passages")

    model = tokenizer = None
    if not args.no_model:
        model, tokenizer = load(args.checkpoint, args.tokenizer)

    def run(q: str) -> None:
        show(answer(index, q, model, tokenizer, k=args.top_k_passages), args.sources)

    if args.question:
        run(args.question)
        return
    print("Ask a question (Ctrl-D or 'quit' to exit).")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"quit", "exit"}:
            break
        if q:
            run(q)


if __name__ == "__main__":
    main()
