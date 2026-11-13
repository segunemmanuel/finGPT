# FinanceGPT

A decoder-only transformer language model built from scratch in PyTorch, specialised for financial text using SEC EDGAR filings.

It uses no HuggingFace and no high-level model APIs. The tokenizer, attention, training loop, sampling and evaluation are all implemented here, and every part of the pipeline (train → fine-tune → evaluate → serve) uses the same model code.

---

## Overview

FinanceGPT is a ~17M parameter autoregressive language model. The project covers the full ML pipeline: getting the data, tokenization, model design, training, evaluation, instruction fine-tuning, and interactive inference through a CLI and a web UI.

It is trained on 10-K filings pulled from the SEC EDGAR API, public-domain economics books from Project Gutenberg, labelled sentiment sentences, and template-generated financial text.

---

## What's inside

### Byte-Pair Encoding tokenizer (`src/tokenizer/bpe.py`)

A GPT-2-style BPE tokenizer trained from scratch on the same corpus as the model (8,000 tokens by default).
- **Training** updates pair counts incrementally with a lazy max-heap, so only the words containing the merged pair are recounted at each step.
- **Encoding** looks up merge ranks and caches each word. The output is identical to applying the merges one by one, but much faster.
- Special tokens are `<PAD> <UNK> <BOS> <EOS> <SEP>`. `<NUM> <PCT> <USD>` are reserved but not emitted yet. Text is lowercased.

### Causal self-attention (`src/model/attention.py`)

Scaled dot-product attention with a fused QKV projection and a causal mask, implemented explicitly. During training and inference, PyTorch's fused `scaled_dot_product_attention` computes the same thing faster. The explicit path is used whenever attention weights are requested, for example by the ASCII `visualize_attention` helper. A test checks that both paths agree.

### Transformer (`src/model/transformer.py`)

- 6 pre-LayerNorm blocks, each with 6 attention heads and a GELU feed-forward network (4× expansion), plus residual connections.
- Learned position embeddings and GPT-2 initialisation, with residual projections scaled down by 1/√(2·layers).
- `generate()` supports greedy decoding, temperature, top-k, top-p, a repetition penalty and batched early stopping at EOS.
- `load_checkpoint()` loads current checkpoints, checkpoints trained in Colab (including ones that pickled a notebook-defined config class), and checkpoints from the older `src/` layout (whose separate Q/K/V weights it converts automatically). New checkpoints store plain data and load with `weights_only=True`.

### Data pipeline (`src/data/dataset.py`)

- **SEC EDGAR**: the 3 most recent 10-K filings for AAPL, MSFT, JPM, BAC, WMT, JNJ, GOOGL and AMZN. Requests are rate-limited, and the MD&A, risk-factor and liquidity sections are extracted.
- **Project Gutenberg**: economics and finance books found through Gutendex.
- **Financial PhraseBank-style** labelled sentiment samples, and **synthetic** earnings and Q&A templates (seeded).
- Downloads are cached in `data/raw/`. Tokens are cached in `data/processed/tokens_<tokenizer-hash>.pt`, so changing the tokenizer can never reuse stale ids. `--offline` uses only cached data.

### Training (`src/training/train.py`)

- AdamW (β₂ = 0.95). Weight decay applies only to weight matrices, not biases, LayerNorm or embeddings.
- Gradient accumulation (effective batch = batch × accum), with the gradients of a partial accumulation at the end of an epoch rescaled.
- Linear warmup followed by cosine decay, scheduled per **optimizer step**.
- Gradient clipping, periodic validation and sample generation, and checkpoints chosen by best validation loss.
- `--resume` restores the model, optimizer, scheduler, step and epoch from `last.pt`.
- The device is picked automatically (CUDA > Apple MPS > CPU), with bf16 autocast on CUDA.

### Fine-tuning & evaluation

- `finetune.py`: instruction tuning on `### Instruction / ### Response` pairs. **The loss covers response tokens only**, so the prompt and padding are masked out.
- `evaluate.py`:
  - Token-weighted perplexity on held-out sentences.
  - Sentiment accuracy, computed by comparing the model's log-likelihood of `positive`, `negative` and `neutral`. This is deterministic, with no sampling involved.
  - Finance-keyword recall in generated text.

### Interfaces

- `generate.py`: a CLI for one prompt or interactive use.
- `app.py`: a Flask chat UI with temperature, top-k and max-token controls. Request parameters are validated and clamped, and a `/health` endpoint is available.

---

## Architecture

```
Input tokens
    │
    ├── Token embedding     (vocab 8000 → 384)
    └── Position embedding  (512 positions → 384)
         │ sum + dropout
    ┌────▼────────────────────┐
    │  Transformer block  × 6 │
    │  LayerNorm              │
    │  Causal self-attention  │  6 heads × 64 dims, fused QKV
    │  + residual             │
    │  LayerNorm              │
    │  Feed-forward           │  384 → 1536 → 384, GELU
    │  + residual             │
    └────┬────────────────────┘
      LayerNorm
         │
      LM head (384 → 8000)
```

| Preset (`--preset`) | Embed | Layers | Heads | FFN | Parameters |
|---|---|---|---|---|---|
| `small` | 128 | 4 | 4 | 512 | ~2.9M |
| `default` | 384 | 6 | 6 | 1,536 | ~17.0M |
| `large` | 512 | 8 | 8 | 2,048 | ~33.7M |

All presets use an 8,000-token vocabulary, a 512-token context window and dropout 0.1. Training uses 256-token sequences by default (`--seq-length`).

---

## Project structure

```
finGPT/
├── app.py                      # Flask web UI
├── generate.py                 # CLI generation
├── requirements.txt / requirements-dev.txt
├── scripts/
│   └── inspect_checkpoint.py   # weight stats + tokenizer sanity check
├── src/
│   ├── inference.py            # shared load() / generate_text()
│   ├── tokenizer/bpe.py
│   ├── model/attention.py
│   ├── model/transformer.py    # config, model, checkpoint I/O
│   ├── data/dataset.py         # downloaders, cleaning, token cache, loaders
│   └── training/
│       ├── train.py
│       ├── finetune.py
│       └── evaluate.py
├── tests/                      # pytest suite (runs in CI)
├── checkpoints/                # (git-ignored) best.pt, last.pt, final.pt, tokenizer.json
└── data/                       # (git-ignored) raw downloads + token cache
```

---

## Setup

```bash
pip install -r requirements.txt          # Python 3.9+, PyTorch 2.1+
# Optional: SEC asks for a real contact in the User-Agent
export SEC_USER_AGENT="Your Name you@example.com"
```

## Usage

```bash
# Pre-train (downloads + caches data, trains the tokenizer if needed)
python src/training/train.py
python src/training/train.py --preset small --max-steps 300     # quick experiment
python src/training/train.py --resume                           # continue from last.pt
python src/training/train.py --offline --no-gutenberg           # cached data only

# Instruction fine-tune
python src/training/finetune.py --base checkpoints/best.pt

# Evaluate
python src/training/evaluate.py --checkpoint checkpoints/finetuned_best.pt

# Generate
python generate.py --prompt "Revenue for the quarter increased" --max_tokens 100 --temperature 0.8
python generate.py                                               # interactive

# Web UI  (add --host 0.0.0.0 to expose it on your network)
python app.py --checkpoint checkpoints/best.pt
```

Example training output:

```
  Step    10/740 | Loss 7.9412 | PPL  2808.31 | LR 6.60e-05 | |g| 1.84 | 3,912 tok/s
  Step   200/740 | Loss 5.1234 | PPL   167.89 | LR 2.71e-04 | |g| 0.62 | 4,105 tok/s
  [Eval @ step 200] val loss 5.3011 | val PPL 200.55
```

## Using the model from Python

```python
from src.model.transformer import FinanceGPT, FinanceGPTConfig
from src.inference import load, generate_text

model = FinanceGPT(FinanceGPTConfig(embed_dim=128, num_layers=4, num_heads=4, ffn_dim=512))
print(f"{model.num_parameters():,} parameters")

model, tokenizer = load("checkpoints/best.pt", "checkpoints/tokenizer.json")
print(generate_text(model, tokenizer, "Operating margin expanded", temperature=0.7))
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The suite checks, among other things:
- the tokenizer gives the same output as the original merge-by-merge encoder;
- attention is causal, and the fused and explicit paths agree;
- a Colab-format checkpoint loads and reproduces the original model's outputs exactly;
- legacy weight names convert correctly;
- the instruction dataset masks prompts;
- a full train run followed by a resume completes, offline.

---

## Key design decisions

- **Pre-LayerNorm.** Normalising before each sublayer keeps gradients well-behaved early in training.
- **One model definition.** Training, fine-tuning, evaluation, the CLI and the web UI all import `src/model`, so a checkpoint means the same thing everywhere.
- **Domain-specific BPE.** A vocabulary trained on financial text keeps terms like "EBITDA" and "amortization" compact.
- **Likelihood-based classification.** Scoring candidate labels is a far more stable metric for a small model than searching sampled text for a label word.
- **SEC EDGAR as the primary source.** Real regulatory filings ground the model in authentic financial language, and the public JSON API needs no authentication.

## Further reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762), Vaswani et al., 2017
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), Radford et al., 2019 (GPT-2)
- [nanoGPT](https://github.com/karpathy/nanoGPT), Andrej Karpathy
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/), Jay Alammar
