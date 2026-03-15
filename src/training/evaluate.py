"""
FinanceGPT Evaluation Metrics

Measures:
1. Perplexity  — on held-out financial text (lower = better)
2. Sentiment accuracy — classify positive/negative/neutral
3. Keyword recall — does generation include expected finance terms

Run:
    python src/training/evaluate.py
    python src/training/evaluate.py --checkpoint checkpoints/finetuned_best.pt
"""

import sys
import math
import argparse
import json
import re
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))

from model.transformer import FinanceGPT, FinanceGPTConfig
from tokenizer.bpe import BPETokenizer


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


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, tokenizer: BPETokenizer):
    FinanceGPTConfig_compat = type('FinanceGPTConfig', (), {})
    cp = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = cp.get('config', FinanceGPTConfig())
    model = FinanceGPT(config)
    model.load_state_dict(cp['model'])
    model.eval()
    return model


def compute_perplexity(model: FinanceGPT, tokenizer: BPETokenizer, texts: list) -> float:
    """Compute average perplexity over a list of texts."""
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for text in texts:
            ids = tokenizer.encode(text)
            if len(ids) < 2:
                continue
            tensor = torch.tensor([ids])
            logits = model(tensor)
            # Loss on all but last position
            loss = F.cross_entropy(
                logits[:, :-1].contiguous().view(-1, logits.size(-1)),
                tensor[:, 1:].contiguous().view(-1),
                reduction='sum'
            )
            total_loss += loss.item()
            total_tokens += tensor.size(1) - 1

    avg_loss = total_loss / max(total_tokens, 1)
    return math.exp(min(avg_loss, 20))


def generate_text(model: FinanceGPT, tokenizer: BPETokenizer, prompt: str,
                  max_tokens: int = 40, temperature: float = 0.3, top_k: int = 10) -> str:
    ids = [tokenizer.vocab.get("<BOS>", 2)] + tokenizer.encode(prompt)
    tensor = torch.tensor([ids])
    with torch.no_grad():
        out = model.generate(tensor, max_new_tokens=max_tokens, temperature=temperature, top_k=top_k)
    return tokenizer.decode(out[0].tolist())


def eval_sentiment(model: FinanceGPT, tokenizer: BPETokenizer) -> dict:
    """
    Prompt model with 'Sentiment: {text} ->' and check if output
    contains the expected sentiment word.
    """
    correct = 0
    results = []

    for text, expected in SENTIMENT_TESTS:
        prompt = f"Sentiment: {text} ->"
        output = generate_text(model, tokenizer, prompt, max_tokens=10, temperature=0.1, top_k=5)
        output_lower = output.lower()
        predicted = "unknown"
        for label in ["positive", "negative", "neutral"]:
            if label in output_lower:
                predicted = label
                break
        hit = predicted == expected
        if hit:
            correct += 1
        results.append({"text": text, "expected": expected, "predicted": predicted, "correct": hit})

    accuracy = correct / len(SENTIMENT_TESTS)
    return {"accuracy": accuracy, "correct": correct, "total": len(SENTIMENT_TESTS), "details": results}


def eval_keyword_recall(model: FinanceGPT, tokenizer: BPETokenizer) -> dict:
    """Generate text from financial prompts and measure finance keyword density."""
    prompts = [
        "The company reported",
        "Revenue increased",
        "Management expects",
        "Operating income",
    ]
    total_words = 0
    keyword_hits = 0
    unique_keywords_seen = set()

    for prompt in prompts:
        output = generate_text(model, tokenizer, prompt, max_tokens=50, temperature=0.5, top_k=20)
        words = output.lower().split()
        total_words += len(words)
        for w in words:
            w_clean = re.sub(r'[^a-z]', '', w)
            if w_clean in FINANCE_KEYWORDS:
                keyword_hits += 1
                unique_keywords_seen.add(w_clean)

    density = keyword_hits / max(total_words, 1)
    coverage = len(unique_keywords_seen) / len(FINANCE_KEYWORDS)
    return {
        "keyword_density": round(density, 4),
        "keyword_coverage": round(coverage, 4),
        "unique_keywords": sorted(unique_keywords_seen),
        "total_words_generated": total_words,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    args = parser.parse_args()

    print("=" * 55)
    print("FINANCEGPT EVALUATION")
    print("=" * 55)
    print(f"Checkpoint : {args.checkpoint}")

    tokenizer = BPETokenizer()
    tokenizer.load(args.tokenizer)

    model = load_model(args.checkpoint, tokenizer)
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters : {params:,}\n")

    # 1. Perplexity
    print("1. PERPLEXITY")
    ppl = compute_perplexity(model, tokenizer, PERPLEXITY_TEXTS)
    print(f"   Avg perplexity: {ppl:.2f}  (lower is better)")
    print()

    # 2. Sentiment accuracy
    print("2. SENTIMENT CLASSIFICATION")
    sent = eval_sentiment(model, tokenizer)
    print(f"   Accuracy: {sent['correct']}/{sent['total']} ({sent['accuracy']*100:.0f}%)")
    for r in sent['details']:
        mark = "✓" if r['correct'] else "✗"
        print(f"   {mark} [{r['expected']:8s}] {r['text'][:55]}")
    print()

    # 3. Keyword recall
    print("3. FINANCE KEYWORD RECALL")
    kw = eval_keyword_recall(model, tokenizer)
    print(f"   Keyword density  : {kw['keyword_density']*100:.1f}% of generated words")
    print(f"   Keyword coverage : {kw['keyword_coverage']*100:.0f}% of vocab ({len(kw['unique_keywords'])}/{len(FINANCE_KEYWORDS)})")
    print(f"   Seen keywords    : {', '.join(kw['unique_keywords']) or 'none'}")
    print()

    # Summary
    print("=" * 55)
    print("SUMMARY")
    print(f"  Perplexity          : {ppl:.2f}")
    print(f"  Sentiment accuracy  : {sent['accuracy']*100:.0f}%")
    print(f"  Keyword coverage    : {kw['keyword_coverage']*100:.0f}%")
    print("=" * 55)

    # Save results
    results = {
        "checkpoint": args.checkpoint,
        "parameters": params,
        "perplexity": round(ppl, 4),
        "sentiment_accuracy": round(sent['accuracy'], 4),
        "keyword_density": kw['keyword_density'],
        "keyword_coverage": kw['keyword_coverage'],
    }
    out_path = Path(args.checkpoint).parent / "eval_results.json"
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
