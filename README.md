# FinanceGPT

A decoder-only transformer language model built entirely from scratch in PyTorch, domain-specialized for financial text via SEC EDGAR filings.

No HuggingFace. No high-level APIs. Every component — tokenizer, attention, training loop — implemented from first principles.

---

## Overview

FinanceGPT is a ~12M parameter autoregressive language model that demonstrates a full understanding of the transformer architecture from the ground up. The project covers the complete ML pipeline: data acquisition, tokenization, model design, training, evaluation, fine-tuning, and interactive inference.

The model is trained on real financial corpora — 10-K/10-Q filings pulled directly from the SEC EDGAR API — and learns to generate coherent financial text, classify sentiment, and answer domain-specific questions.

---

## What Was Built

### Byte-Pair Encoding Tokenizer (`src/tokenizer/bpe.py`)

A BPE tokenizer trained from scratch on financial text, following the GPT-2/3 methodology. Learns subword merges from the training corpus, handles out-of-vocabulary terms gracefully via character fallback, and introduces domain-specific special tokens (`<NUM>`, `<PCT>`, `<USD>`) to improve numerical representation. Trained to a vocabulary of 8,000 tokens.

### Multi-Head Causal Self-Attention (`src/model/attention.py`)

Full implementation of scaled dot-product attention with learned Query, Key, and Value projections. Implements causal masking via a lower-triangular boolean matrix to enforce the autoregressive property — no token can attend to future positions. Includes an attention weight visualization utility for interpretability.

### Transformer Architecture (`src/model/transformer.py`)

A decoder-only stack of 6 transformer blocks, each with:
- Pre-LayerNorm (more stable than post-norm during training)
- Multi-head self-attention (8 heads)
- Position-wise feed-forward network with GELU activation (4× expansion)
- Residual connections for gradient flow through depth

Token and learned positional embeddings feed into the stack, with a final linear projection to vocabulary logits.

### Training Pipeline (`src/training/train.py`)

A full training loop implementing:
- **Gradient accumulation** (effective batch size 32 from physical batch 8) — enables training on CPU within memory constraints
- **Cosine annealing with linear warmup** — learning rate schedule from 0 to 3e-4 over 100 warmup steps, then cosine decay to 1e-5
- **Gradient clipping** at norm 1.0 to prevent exploding gradients
- **Checkpoint management** — saves best and final model weights, logs metrics to JSON

### Data Pipeline (`src/data/dataset.py`)

Integrates multiple financial data sources:
- **SEC EDGAR API** — live downloads of 10-K and 10-Q filings for 8 major companies (AAPL, MSFT, JPM, BAC, WMT, JNJ, GOOGL, AMZN) with respectful rate limiting (0.12s between requests per SEC policy)
- **Financial PhraseBank** — labeled sentiment data
- **Synthetic templates** — earnings statements, Q&A pairs, analyst commentary

Includes an HTML/boilerplate text cleaner, chunking, and disk caching to avoid redundant network requests.

### Evaluation & Fine-tuning (`src/training/evaluate.py`, `src/training/finetune.py`)

- **Perplexity** measurement on held-out financial text
- **Sentiment classification accuracy** on labeled financial sentences
- **Keyword recall** — checks coherence of generated financial terminology
- **Instruction fine-tuning** on 20+ Q&A and sentiment pairs in GPT-style prompt format

### Interactive Web UI (`app.py`)

A Flask application that loads trained weights and serves a dark-themed chat interface. Exposes temperature (0.1–1.5) and top-K sampling (1–50) as adjustable inference parameters. Runs on `0.0.0.0:5000`.

---

## Architecture

```
Input Tokens
    │
    ├── Token Embeddings (vocab_size=8000, dim=256)
    └── Positional Embeddings (max_len=512)
         │
         └── sum
              │
    ┌─────────▼──────────┐
    │  Transformer Block │  × 6
    │  ─────────────────  │
    │  LayerNorm          │
    │  MultiHeadAttention │  (8 heads, causal mask)
    │  + residual         │
    │  LayerNorm          │
    │  FeedForward        │  (dim 256 → 1024 → 256, GELU)
    │  + residual         │
    └─────────────────────┘
              │
         LayerNorm
              │
         LM Head (256 → 8000)
              │
         Output Logits
```

| Hyperparameter | Value |
|---|---|
| Parameters | ~12M |
| Vocabulary | 8,000 BPE tokens |
| Embedding dim | 256 |
| Layers | 6 |
| Attention heads | 8 |
| Context window | 512 tokens |
| FFN hidden dim | 1,024 |
| Dropout | 0.1 |

---

## Project Structure

```
financegpt/
├── app.py                      # Flask inference server + web UI
├── generate.py                 # Standalone generation script
├── requirements.txt
│
├── src/
│   ├── tokenizer/
│   │   └── bpe.py              # BPE tokenizer (train, encode, decode)
│   ├── model/
│   │   ├── attention.py        # Multi-head causal self-attention
│   │   └── transformer.py      # FinanceGPTConfig, TransformerBlock, FinanceGPT
│   ├── data/
│   │   └── dataset.py          # SEC EDGAR downloader, text cleaner, DataLoader
│   └── training/
│       ├── train.py            # Training loop, LR schedule, checkpointing
│       ├── evaluate.py         # Perplexity, sentiment accuracy, keyword recall
│       └── finetune.py         # Instruction fine-tuning
│
├── checkpoints/                # Trained model weights (~180MB)
│   ├── best.pt
│   ├── final.pt
│   └── tokenizer.json
└── data/
    └── raw/sec/                # Cached SEC filing metadata
```

---

## Setup

```bash
pip install -r requirements.txt
```

**Requirements:** Python 3.8+, PyTorch 2.0+, Flask 3.0+

---

## Usage

### Train from scratch

```bash
python src/training/train.py
```

Training runs on CPU. Expect 2–4 hours for 10 epochs on the default config.

```
EPOCH 1/10
  Step   10 | Loss: 8.9432 | PPL: 7643.21 | LR: 6.00e-05
  Step   50 | Loss: 6.4821 | PPL: 654.32  | LR: 1.80e-04
  Step  100 | Loss: 5.1234 | PPL: 167.89  | LR: 3.00e-04
```

### Generate text

```bash
python generate.py --prompt "Revenue for the quarter increased" --max_tokens 100 --temperature 0.8
```

### Run the web UI

```bash
python app.py
# Open http://localhost:5000
```

### Fine-tune on instruction data

```bash
python src/training/finetune.py
```

---

## Configuring the Model

```python
from src.model.transformer import FinanceGPTConfig, FinanceGPT

# Smaller — faster iteration
config = FinanceGPTConfig(embed_dim=128, num_layers=4, num_heads=4)

# Larger — better quality (requires more memory/time)
config = FinanceGPTConfig(embed_dim=512, num_layers=8, num_heads=8)

model = FinanceGPT(config)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
```

---

## Expected Results

| Metric | Value |
|---|---|
| Final training loss | ~4.0–5.0 |
| Perplexity | ~50–150 |
| Sentiment accuracy | Improves with fine-tuning |

---

## Key Design Decisions

**Pre-LayerNorm over Post-LayerNorm** — normalizing activations before the attention and FFN sublayers (rather than after) produces more stable training dynamics, especially in the early stages where gradients are large.

**Gradient accumulation** — accumulating gradients over 4 steps before updating allows an effective batch size of 32 without the memory cost, making the training config viable on a standard CPU.

**Domain-specific BPE vocabulary** — training the tokenizer on financial text rather than using a general-purpose vocabulary means the model represents domain terms like "EBITDA", "amortization", and "basis points" as single tokens rather than fragmented subwords, improving both efficiency and coherence.

**SEC EDGAR as primary data source** — using real regulatory filings rather than synthetic data alone grounds the model in authentic financial language. The SEC's public JSON API provides structured access to 10-K/10-Q documents without authentication.

---

## Further Reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al., 2017
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) — Brown et al., 2020 (GPT-3)
- [nanoGPT](https://github.com/karpathy/nanoGPT) — Andrej Karpathy's minimal reference implementation
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — Jay Alammar

---

Built from first principles to understand how language models actually work.
