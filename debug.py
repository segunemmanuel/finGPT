import torch
import json
import re

# Load model
FinanceGPTConfig = type('FinanceGPTConfig', (), {})  # satisfy pickle
checkpoint = torch.load("checkpoints/best.pt", map_location="cpu", weights_only=False)
model_state = checkpoint['model']

# Check weights are not zeros
print("=== WEIGHT CHECK ===")
for key in ['token_emb.weight', 'blocks.0.attn.qkv.weight', 'lm_head.weight']:
    w = model_state[key]
    print(f"{key}:")
    print(f"  Shape: {w.shape}")
    print(f"  Mean: {w.mean().item():.6f}")
    print(f"  Std: {w.std().item():.6f}")
    print(f"  Min: {w.min().item():.6f}")
    print(f"  Max: {w.max().item():.6f}")
    print()

# Check tokenizer encoding
print("=== TOKENIZER CHECK ===")
with open("checkpoints/tokenizer.json") as f:
    data = json.load(f)

vocab = {k: int(v) for k, v in data['vocab'].items()}
merges = [tuple(m) for m in data['merges']]

# What token ID is comma?
print(f"Comma ',' token ID: {vocab.get(',', 'NOT FOUND')}")
print(f"Space+and ' and' token ID: {vocab.get(' and', 'NOT FOUND')}")
print(f"'and' token ID: {vocab.get('and', 'NOT FOUND')}")

# Check if comma has low ID (would be selected often if model defaults to common tokens)
comma_id = vocab.get(',', -1)
and_id = vocab.get(' and', vocab.get('and', -1))
print(f"\nComma ID: {comma_id}")
print(f"And ID: {and_id}")

# Find what token has highest ID vs lowest
sorted_vocab = sorted(vocab.items(), key=lambda x: x[1])
print(f"\nLowest IDs (most basic): {sorted_vocab[:15]}")
print(f"Highest IDs (learned merges): {sorted_vocab[-10:]}")