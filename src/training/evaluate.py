"""
FinanceGPT evaluation.

1. Perplexity on held-out financial sentences (lower is better)
2. Sentiment accuracy: for "Sentiment: {text} ->", which label (positive /
   negative / neutral) does the model assign the highest log-probability?
   This is deterministic and doesn't depend on sampling luck.
3. Finance keyword recall in sampled generations

    python src/training/evaluate.py
    python src/training/evaluate.py --checkpoint checkpoints/finetuned_best.pt
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.dataset import FinancialPhraseBank, sentiment_text  # noqa: E402
from src.inference import DEFAULT_CHECKPOINT, DEFAULT_TOKENIZER, generate_text, load  # noqa: E402
from src.model.transformer import FinanceGPT  # noqa: E402
from src.tokenizer.bpe import BPETokenizer  # noqa: E402

LABELS = ["positive", "negative", "neutral"]


# ── Test data ─────────────────────────────────────────────────────────────────

PERPLEXITY_TEXTS = [
    "Revenue increased 12% year-over-year driven by strong cloud segment growth.",
    "The company reported earnings per share of $2.47, exceeding analyst estimates of $2.35.",
    "Operating margins expanded 180 basis points to 43.2% due to manufacturing efficiencies.",
    "Management lowered full-year guidance citing macroeconomic headwinds and FX pressures.",
    "Free cash flow generation remained robust at $8.4 billion for the quarter.",
    "The board approved a $5 billion share buyback program to return capital to shareholders.",
    "Gross profit declined as cost of goods sold increased amid inflationary pressures.",
    "Net income rose 18% to $3.1 billion, reflecting strong revenue growth and cost discipline.",
]

SENTIMENT_TESTS = [
    ("Revenue exceeded analyst expectations by 15%",       "positive"),
    ("Strong demand drove record quarterly earnings",       "positive"),
    ("The acquisition is expected to be accretive",        "positive"),
    ("Revenue declined 8% due to weak consumer demand",    "negative"),
    ("Management lowered guidance for the fiscal year",    "negative"),
    ("Credit rating was downgraded to junk status",        "negative"),
    ("Revenue was $45.2 billion for the quarter",          "neutral"),
    ("The annual meeting will be held in May",             "neutral"),
]

FINANCE_KEYWORDS = [
    "revenue", "earnings", "profit", "margin", "cash", "growth",
    "quarter", "fiscal", "operating", "income", "share", "market",
]


# ── Metrics ───────────────────────────────────────────────────────────────────

@torch.no_grad()
def compute_perplexity(model: FinanceGPT, tokenizer: BPETokenizer, texts: List[str]) -> float:
    """Token-weighted perplexity over texts (each prefixed with <BOS>)."""
    total_nll, total_tokens = 0.0, 0
    device = next(model.parameters()).device
    for text in texts:
        ids = tokenizer.encode(text, add_bos=True)[: model.config.max_seq_len]
        if len(ids) < 2:
            continue
        x = torch.tensor([ids], device=device)
        logits, _ = model(x)
        total_nll += F.cross_entropy(logits[0, :-1], x[0, 1:], reduction="sum").item()
        total_tokens += len(ids) - 1
    return math.exp(min(total_nll / max(total_tokens, 1), 20))


@torch.no_grad()
def sequence_logprob(model: FinanceGPT, prefix: List[int], continuation: List[int]) -> float:
    """Sum of log P(continuation | prefix)."""
    device = next(model.parameters()).device
    ids = (prefix + continuation)[-model.config.max_seq_len:]
    n = len(continuation)
    x = torch.tensor([ids], device=device)
    logits, _ = model(x)
    logp = F.log_softmax(logits[0, :-1].float(), dim=-1)
    targets = x[0, 1:]
    return logp[-n:].gather(1, targets[-n:].unsqueeze(1)).sum().item()


def sentiment_test_set(raw_dir: str = "./data/raw", offline: bool = True,
                       agreement: str = "AllAgree") -> List:
    """Held-out PhraseBank test split if it has been downloaded, else the built-in tests."""
    pb = FinancialPhraseBank(raw_dir, agreement=agreement, offline=offline)
    _, test = pb.split()
    if test:
        return [(d["text"], d["sentiment"]) for d in test]
    return SENTIMENT_TESTS


def eval_sentiment(model: FinanceGPT, tokenizer: BPETokenizer, tests: List = None,
                   max_examples: int = 500) -> Dict:
    tests = (tests or SENTIMENT_TESTS)[:max_examples]
    correct, details = 0, []
    for text, expected in tests:
        # Build the prompt from the same template used in training data
        prompt = sentiment_text(text, "").rstrip()
        prefix = tokenizer.encode(prompt, add_bos=True)
        scores = {lab: sequence_logprob(model, prefix, tokenizer.encode(" " + lab)) for lab in LABELS}
        predicted = max(scores, key=scores.get)
        hit = predicted == expected
        correct += hit
        details.append({"text": text, "expected": expected, "predicted": predicted, "correct": hit,
                        "scores": {k: round(v, 3) for k, v in scores.items()}})
    return {"accuracy": correct / len(tests), "correct": correct, "total": len(tests),
            "details": details}


def eval_keyword_recall(model: FinanceGPT, tokenizer: BPETokenizer, seed: int = 0) -> Dict:
    prompts = ["The company reported", "Revenue increased", "Management expects", "Operating income"]
    total_words, hits, seen = 0, 0, set()
    for i, prompt in enumerate(prompts):
        out = generate_text(model, tokenizer, prompt, max_new_tokens=50, temperature=0.5,
                            top_k=20, include_prompt=False, seed=seed + i)
        for w in out.lower().split():
            w = re.sub(r"[^a-z]", "", w)
            total_words += 1
            if w in FINANCE_KEYWORDS:
                hits += 1
                seen.add(w)
    return {"keyword_density": round(hits / max(total_words, 1), 4),
            "keyword_coverage": round(len(seen) / len(FINANCE_KEYWORDS), 4),
            "unique_keywords": sorted(seen), "total_words_generated": total_words}


# ── Main ──────────────────────────────────────────────────────────────────────

def main(argv=None) -> Dict:
    parser = argparse.ArgumentParser(description="Evaluate a FinanceGPT checkpoint")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--output", default=None, help="results JSON (default: next to checkpoint)")
    parser.add_argument("--data-dir", default="./data", help="where the PhraseBank test split is cached")
    parser.add_argument("--max-sentiment", type=int, default=500)
    args = parser.parse_args(argv)

    print("=" * 55 + "\nFINANCEGPT EVALUATION\n" + "=" * 55)
    print(f"Checkpoint : {args.checkpoint}")
    model, tokenizer = load(args.checkpoint, args.tokenizer)
    params = model.num_parameters()
    print(f"Parameters : {params:,}\n")

    ppl = compute_perplexity(model, tokenizer, PERPLEXITY_TEXTS)
    print(f"1. PERPLEXITY\n   {ppl:.2f}  (lower is better)\n")

    tests = sentiment_test_set(str(Path(args.data_dir) / "raw"))
    source = "PhraseBank held-out split" if tests is not SENTIMENT_TESTS else "built-in examples"
    sent = eval_sentiment(model, tokenizer, tests, max_examples=args.max_sentiment)
    print(f"2. SENTIMENT (label likelihood, {source})\n   Accuracy: {sent['correct']}/{sent['total']} "
          f"({sent['accuracy'] * 100:.0f}%)  [chance = 33%]")
    for r in sent["details"][:10]:
        mark = "✓" if r["correct"] else "✗"
        print(f"   {mark} [{r['expected']:8s} -> {r['predicted']:8s}] {r['text'][:50]}")
    print()

    kw = eval_keyword_recall(model, tokenizer)
    print("3. FINANCE KEYWORD RECALL")
    print(f"   Density  : {kw['keyword_density'] * 100:.1f}% of generated words")
    print(f"   Coverage : {len(kw['unique_keywords'])}/{len(FINANCE_KEYWORDS)} keywords "
          f"({', '.join(kw['unique_keywords']) or 'none'})\n")

    results = {"checkpoint": args.checkpoint, "parameters": params, "perplexity": round(ppl, 4),
               "sentiment_accuracy": round(sent["accuracy"], 4),
               "keyword_density": kw["keyword_density"], "keyword_coverage": kw["keyword_coverage"]}
    out_path = Path(args.output) if args.output else Path(args.checkpoint).with_name(
        Path(args.checkpoint).stem + "_eval.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Results saved to {out_path}")
    return results


if __name__ == "__main__":
    main()
