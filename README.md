# FinanceGPT

A decoder-only transformer language model built from scratch in PyTorch, specialised for financial text using SEC EDGAR filings.

It uses no HuggingFace and no high-level model APIs. The tokenizer, attention (including RoPE and a KV cache), training loop, BM25 retrieval, sampling and evaluation are all implemented here. Every part of the pipeline (train → fine-tune → evaluate → generate → ask questions about a filing) uses the same model code.

---

## Overview

FinanceGPT is a ~14M parameter autoregressive language model, and the project covers the full ML pipeline:
- **Data:** 10-K and 10-Q filings for ~50 large companies, plus the Financial PhraseBank and other sources, with de-duplication.
- **Tokenizer:** a domain BPE tokenizer with number normalization.
- **Model:** a modern transformer (RoPE, RMSNorm, SwiGLU, tied embeddings).
- **Training:** pre-training and instruction fine-tuning, on CPU or a free Colab GPU.
- **Evaluation** and **interactive use:** a CLI, a web UI, and question answering over real filings.

---

## What's inside

### Tokenizer (`src/tokenizer/bpe.py`)

A GPT-2-style BPE tokenizer trained from scratch on the same corpus as the model (8,000 tokens by default).
- **Number normalization** (on by default for new tokenizers) replaces dollar amounts, percentages and other numbers with the atomic tokens `<USD>`, `<PCT>` and `<NUM>`. For example, `"Revenue was $89.5 billion, up 8% in fiscal 2023"` becomes `"revenue was <USD>, up <PCT> in fiscal 2023"`.
  - Four-digit years and identifiers such as `10-K`, `Q3` and `3.5x` are left as text.
  - The model learns how numbers are used instead of memorising digit fragments.
  - Turn it off with `--no-normalize-numbers`.
- **Training** updates pair counts incrementally with a lazy max-heap.
- **Encoding** uses merge ranks and a per-word cache. The output is identical to applying the merges one by one, but much faster.
- Tokenizer files saved before number normalization existed load unchanged and keep raw digits.

### Model (`src/model/`)

| Option (`FinanceGPTConfig`) | Default | Alternative | Why |
|---|---|---|---|
| `pos_encoding` | `rope`: rotary embeddings | `learned` | Encodes *relative* position directly in q·k |
| `norm` | `rmsnorm` | `layernorm` | Cheaper and as stable; used by LLaMA |
| `ffn_type` | `swiglu`, hidden size ≈ 8/3 × d | `gelu`, 4 × d | A gated FFN gives better quality for the same parameters |
| `tie_weights` | `True` | `False` | Input embedding = output layer; saves vocab × d parameters |

- **KV cache:** generation reuses the keys and values from earlier steps, so each new token costs one position instead of re-running the whole prefix. When the 512-token window fills, the cache is rebuilt. Tests check that cached and uncached outputs are identical.
- **Attention** runs either as explicit "from scratch" maths or through PyTorch's fused `scaled_dot_product_attention` (the default, which is faster). Attention weights can be visualised with `visualize_attention`.
- **Sampling:** `generate()` supports greedy decoding, temperature, top-k, top-p, a repetition penalty and batched stopping at EOS.
- **Checkpoints:** `load_checkpoint()` reads the architecture off the weights themselves. Older checkpoints (the Colab-trained GPT-2-style model and the original `src/` layout) therefore load with the settings they were trained with. `--legacy-arch` trains that original architecture again.

### Data (`src/data/dataset.py`)

- **SEC EDGAR:** 10-K and 10-Q filings for about 50 large companies across tech, financials, healthcare, consumer, industrial and energy, by default the 4 most recent filings of each form.
  - CIKs are resolved from SEC's ticker map.
  - The primary document comes from the submissions API.
  - The inline-XBRL HTML is cleaned while keeping the visible facts.
  - The MD&A, risk-factor and liquidity sections are extracted.
- **De-duplication:** filings repeat boilerplate every quarter, so repeated paragraphs (compared with case, whitespace and digits normalised) are kept once.
- **Financial PhraseBank** ([Malo et al., 2014](https://arxiv.org/abs/1307.5336), CC BY-NC-SA 3.0, non-commercial):
  - downloaded from the Hugging Face hub;
  - selectable annotator-agreement level;
  - a deterministic held-out 20% test split, so evaluation never sees training sentences;
  - falls back to a small built-in sample when offline.
- **Project Gutenberg** economics books, and seeded **synthetic** earnings and Q&A text.
- **Caching:** downloads are cached in `data/raw/`. The token cache is keyed by both the tokenizer and every option that changes the corpus, so it can't go stale. `--offline` uses the cache only.

### Training (`src/training/train.py`)

- AdamW (β₂ = 0.95), with weight decay on weight matrices only.
- Gradient accumulation, and warmup followed by cosine decay per optimizer step.
- Gradient clipping, periodic validation and sample generation, and best-checkpoint selection on validation loss.
- `--resume` from `last.pt`.
- The device is picked automatically (CUDA > Apple MPS > CPU), with bf16 on CUDA.

### Fine-tuning & evaluation

- `finetune.py` instruction-tunes on finance Q&A and sentiment pairs, plus **synthetic filing-Q&A examples** (context → question → the sentence that answers it), which teach the model the format used by `ask.py`. The loss covers response tokens only.
- `evaluate.py` reports:
  - perplexity;
  - sentiment accuracy by label log-likelihood, on the **PhraseBank held-out split** once it has been downloaded;
  - finance-keyword recall.

### Ask questions about a filing (`src/rag.py`, `ask.py`)

```bash
python ask.py --ticker AAPL --question "What drove the change in net sales?" --sources
```

1. Downloads and caches the company's latest 10-K or 10-Q, cleans it, and splits it into overlapping passages tagged with their Item section.
2. Retrieves the most relevant passages with **BM25** (implemented from scratch).
3. Returns an **extractive answer**: the best-matching sentences, quoted verbatim from the filing.
4. Returns a **generated answer**: FinanceGPT continues an instruction prompt that contains as much retrieved context as fits in its window.
5. Always lists the sources.

The extractive answer is reliable. The generated one is a demo at this model size, so check it against the sources.

### Interfaces

- `generate.py`: a CLI for one prompt or interactive use.
- `ask.py`: a CLI for filing questions.
- `app.py`: a Flask UI with two modes, **Generate** and **Ask a filing** (ticker + 10-K/10-Q, with sources under each answer). Request parameters are validated and clamped, and a `/health` endpoint is available.

---

## Architecture (default)

```
Input tokens
    │
    └── Token embedding (vocab 8000 → 384)  ◄──────────┐ tied
         │ dropout                                      │
    ┌────▼────────────────────────┐                     │
    │  Transformer block  × 6     │                     │
    │  RMSNorm                    │                     │
    │  Causal self-attention      │  6 heads × 64, fused QKV, RoPE on q/k, KV cache
    │  + residual                 │                     │
    │  RMSNorm                    │                     │
    │  SwiGLU FFN                 │  384 → 1024 (×2, gated) → 384
    │  + residual                 │                     │
    └────┬────────────────────────┘                     │
      RMSNorm                                           │
         │                                              │
      LM head (384 → 8000) ─────────────────────────────┘
```

| Preset (`--preset`) | Embed | Layers | Heads | FFN (SwiGLU) | Parameters | With `--legacy-arch` |
|---|---|---|---|---|---|---|
| `small` | 128 | 4 | 4 | 352 | ~1.8M | ~2.9M |
| `default` | 384 | 6 | 6 | 1,024 | ~13.7M | ~17.0M |
| `large` | 512 | 8 | 8 | 1,376 | ~29.4M | ~33.7M |

All presets use an 8,000-token vocabulary, a 512-token context window and dropout 0.1.

---

## Project structure

```
finGPT/
├── app.py                      # Flask web UI (Generate + Ask a filing)
├── ask.py                      # CLI: questions about an SEC filing
├── generate.py                 # CLI: text generation
├── notebooks/
│   └── train_colab.ipynb       # train / fine-tune / evaluate on a free Colab GPU
├── scripts/
│   └── inspect_checkpoint.py
├── src/
│   ├── inference.py            # shared load() / generate_text()
│   ├── rag.py                  # passages, BM25, extractive + generative answers
│   ├── tokenizer/bpe.py
│   ├── model/attention.py      # attention, RoPE, KV cache
│   ├── model/transformer.py    # config, RMSNorm, SwiGLU, model, checkpoint I/O
│   ├── data/dataset.py         # EDGAR, PhraseBank, Gutenberg, cleaning, dedup, loaders
│   └── training/{train,finetune,evaluate}.py
├── tests/                      # pytest suite (runs in CI)
├── checkpoints/                # (git-ignored)
└── data/                       # (git-ignored) raw downloads + token cache
```

---

## Setup

```bash
pip install -r requirements.txt          # Python 3.9+, PyTorch 2.1+
export SEC_USER_AGENT="Your Name you@example.com"   # SEC asks for a contact address
```

## Usage

```bash
# Pre-train (downloads + caches data, trains the tokenizer if needed)
python src/training/train.py
python src/training/train.py --preset small --max-steps 300           # quick experiment
python src/training/train.py --tickers AAPL,MSFT,JPM --forms 10-K      # pick the corpus
python src/training/train.py --legacy-arch                             # original GPT-2 style
python src/training/train.py --resume                                  # continue from last.pt

# Instruction fine-tune (includes filing-Q&A examples)
python src/training/finetune.py --base checkpoints/best.pt

# Evaluate
python src/training/evaluate.py --checkpoint checkpoints/finetuned_best.pt

# Generate
python generate.py --prompt "Revenue for the quarter increased" --max_tokens 100

# Ask a filing
python ask.py --ticker JPM --form 10-Q --question "How did net interest income change?"
python ask.py --file my_filing.htm --no-model          # retrieval + extractive answer only

# Web UI  (add --host 0.0.0.0 to expose it on your network)
python app.py --checkpoint checkpoints/finetuned_best.pt
```

### Train on a free GPU

Open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Google Colab, switch the runtime to a GPU, set your SEC contact, and run the cells. Checkpoints and downloaded data live in your Google Drive, so after a disconnect you just rerun the cells and training resumes. The notebook pre-trains with larger batches and the full 512-token context, then fine-tunes, evaluates, demos `ask.py` and plots the loss curve.

## Using the model from Python

```python
from src.inference import load, generate_text
from src.rag import FilingIndex, answer

model, tokenizer = load("checkpoints/finetuned_best.pt", "checkpoints/tokenizer.json")
print(generate_text(model, tokenizer, "Operating margin expanded", temperature=0.7))

index = FilingIndex.from_ticker("MSFT", "10-K")
result = answer(index, "What are the main competitive risks?", model, tokenizer)
print(result["extractive"], result["sources"][0]["section"])
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The suite covers, among other things:
- KV-cache generation matching full recomputation, for every architecture;
- RoPE depending only on relative position;
- architecture detection from old checkpoints, and a Colab-format checkpoint reproducing the original outputs;
- number normalization;
- EDGAR and PhraseBank handling against offline fixtures in the real API formats, and dedup;
- BM25 retrieval and filing Q&A, including the `/ask` endpoint;
- an offline train + resume run.

---

## Key design decisions

- **Modern defaults, old checkpoints still load.** The architecture is read from the weights, so switching defaults never breaks a saved model.
- **Normalised numbers.** A small model can't learn arithmetic from digit fragments; placeholders let it learn how numbers are *used* ("rose <PCT>", "<USD> buyback").
- **Retrieval for facts.** A model this size can't memorise company facts, so `ask.py` retrieves them and quotes the filing, with the model's answer shown alongside, not instead.
- **Held-out evaluation.** The PhraseBank split is decided by a hash of each sentence, so it's stable across runs and never leaks into training.
- **Pre-norm, likelihood-based classification, and a single model definition**, as before.

## Further reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762), Vaswani et al., 2017
- [RoFormer: Rotary Position Embedding](https://arxiv.org/abs/2104.09864), Su et al., 2021
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), Shazeer, 2020
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467), Zhang & Sennrich, 2019
- [Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts](https://arxiv.org/abs/1307.5336), Malo et al., 2014 (Financial PhraseBank)
- [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf), Robertson & Zaragoza, 2009
- [nanoGPT](https://github.com/karpathy/nanoGPT), Andrej Karpathy
