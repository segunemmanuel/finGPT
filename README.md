# FinanceGPT 🏦

**A small GPT trained from scratch on financial text.**

Built for learning — every component implemented from first principles.

## 🎯 What You'll Learn

| Component | Concepts |
|-----------|----------|
| **Tokenizer (BPE)** | How text becomes numbers, vocabulary learning, subword encoding |
| **Attention** | Query-Key-Value, multi-head attention, causal masking |
| **Transformer** | Residual connections, layer norm, position embeddings |
| **Training** | Cross-entropy loss, gradient accumulation, LR scheduling |

## 🏗️ Architecture

```
FinanceGPT (~12M parameters)
├── Vocabulary: 8,000 tokens (BPE)
├── Embedding dimension: 256
├── Transformer layers: 6
├── Attention heads: 8
├── Context window: 512 tokens
└── FFN hidden dim: 1,024
```

## 📂 Project Structure

```
financegpt/
├── src/
│   ├── tokenizer/
│   │   └── bpe.py           # Byte-Pair Encoding from scratch
│   ├── model/
│   │   ├── attention.py     # Multi-head self-attention
│   │   └── transformer.py   # Full transformer + FinanceGPT
│   ├── data/
│   │   └── dataset.py       # Data pipeline & loaders
│   └── training/
│       └── train.py         # Training loop
├── checkpoints/             # Saved models
├── data/                    # Training data
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Setup

```bash
cd financegpt
pip install -r requirements.txt
```

### 2. Test Individual Components

```bash
# Test tokenizer
python src/tokenizer/bpe.py

# Test attention mechanism
python src/model/attention.py

# Test full model
python src/model/transformer.py

# Test data pipeline
python src/data/dataset.py
```

### 3. Train the Model

```bash
python src/training/train.py
```

Expected output:
```
EPOCH 1/5
  Step    10 | Loss: 8.9432 | PPL: 7643.21 | LR: 6.00e-05
  Step    20 | Loss: 8.2156 | PPL: 3692.45 | LR: 1.20e-04
  ...
  Step   100 | Loss: 5.1234 | PPL: 167.89  | LR: 3.00e-04
```

## 📊 Training Data Sources

| Source | Description |
|--------|-------------|
| SEC EDGAR | 10-K filings, MD&A sections (synthetic samples) |
| Financial PhraseBank | Labeled sentiment data |
| Synthetic | Generated earnings sentences, Q&A pairs |

## 🎓 Learning Path

### Week 1: Tokenization
- [ ] Read `bpe.py` line by line
- [ ] Understand pair frequency counting
- [ ] Implement merge operation
- [ ] Visualize vocabulary learned from financial text

### Week 2: Attention
- [ ] Understand Q, K, V projections
- [ ] Implement scaled dot-product attention
- [ ] Add causal masking
- [ ] Visualize attention patterns

### Week 3: Transformer
- [ ] Build single transformer block
- [ ] Understand residual connections
- [ ] Stack layers
- [ ] Add embeddings

### Week 4: Training
- [ ] Implement training loop
- [ ] Add gradient accumulation
- [ ] Monitor loss and perplexity
- [ ] Generate text!

## 📈 Expected Results

With the default config on CPU:
- **Training time**: 2-4 hours
- **Final loss**: ~4.0-5.0
- **Final perplexity**: ~50-150

The model will learn to:
- Complete financial sentences coherently
- Recognize positive/negative sentiment patterns
- Answer simple financial Q&A

## 🔧 Customization

### Adjust Model Size

```python
# Smaller (faster, worse)
config = FinanceGPTConfig(
    embed_dim=128,
    num_layers=4,
    num_heads=4,
)

# Larger (slower, better)
config = FinanceGPTConfig(
    embed_dim=512,
    num_layers=8,
    num_heads=8,
)
```

### Add More Data

Edit `src/data/dataset.py` to:
1. Download real SEC filings from EDGAR
2. Add financial news APIs
3. Include more synthetic templates

### Fine-tune for Tasks

```python
# Sentiment analysis format
"Sentiment: Revenue grew 15% -> positive"

# Q&A format
"Question: What is EBITDA? Answer: Earnings before..."

# Summarization format
"Summarize: [long text] Summary: [short text]"
```

## 🧠 Key Insights

### Why BPE?
- Handles unknown words gracefully
- Learns domain-specific tokens ("EBITDA", "quarterly")
- Balances vocabulary size and sequence length

### Why Causal Masking?
- Prevents "cheating" by looking at future tokens
- Essential for autoregressive generation
- Enables left-to-right text generation

### Why Residual Connections?
- Allow gradients to flow through deep networks
- Enable training of 6+ layer transformers
- Each layer adds to, rather than replaces, representation

## 📚 Further Reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original transformer paper
- [nanoGPT](https://github.com/karpathy/nanoGPT) - Andrej Karpathy's minimal GPT
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) - Visual explanation

## 🤝 Next Steps

1. **Add real data**: Connect to SEC EDGAR API
2. **Scale up**: Use Google Colab GPU for larger model
3. **Fine-tune**: Instruction tuning for specific tasks
4. **Evaluate**: Build test sets for sentiment/Q&A accuracy
5. **Deploy**: Create simple API for inference

---

Built with 💡 for learning transformers from scratch.
