import torch
import json

# Check model
checkpoint = torch.load("checkpoints/best.pt", map_location="cpu", weights_only=False)
print("Checkpoint keys:", list(checkpoint.keys()))

# Check tokenizer
with open("checkpoints/tokenizer.json") as f:
    data = json.load(f)

# Test tokenizer
text = "revenue increased"
vocab = data['vocab']
merges = [tuple(m) for m in data['merges']]

# Simple encode test
print(f"\nText: '{text}'")
print(f"Vocab has 'revenue': {'revenue' in vocab}")
print(f"Vocab has ' revenue': {' revenue' in vocab}")
print(f"Vocab has 'incr': {'incr' in vocab}")
print(f"Vocab has 'increased': {'increased' in vocab}")
print(f"Vocab has ' increased': {' increased' in vocab}")

# Show some learned merges
print(f"\nFirst 10 merges: {merges[:10]}")
print(f"Last 10 merges: {merges[-10:]}")