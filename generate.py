import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import json
import re
from dataclasses import dataclass
from typing import List, Dict, Tuple


# ============ TOKENIZER ============
class BPETokenizer:
    def __init__(self):
        self.vocab = {}
        self.inverse_vocab = {}
        self.merges = []
        self.pattern = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""")

    def load(self, path: str):
        with open(path, 'r') as f:
            data = json.load(f)
        self.vocab = data["vocab"]
        self.merges = [tuple(m) for m in data["merges"]]
        self.inverse_vocab = {int(v): k for k, v in self.vocab.items()}
        print(f"Loaded tokenizer: {len(self.vocab)} tokens")

    def encode(self, text: str) -> List[int]:
        tokens = []
        words = self.pattern.findall(text.lower())
        for word in words:
            word_tokens = list(word)
            for merge in self.merges:
                i = 0
                while i < len(word_tokens) - 1:
                    if (word_tokens[i], word_tokens[i + 1]) == merge:
                        word_tokens = word_tokens[:i] + [word_tokens[i] + word_tokens[i + 1]] + word_tokens[i + 2:]
                    else:
                        i += 1
            for token in word_tokens:
                tokens.append(int(self.vocab.get(token, self.vocab.get("<UNK>", 1))))
        return tokens

    def decode(self, token_ids: List[int]) -> str:
        special = {0, 1, 2, 3, 4, 5, 6, 7}  # Skip special tokens
        return "".join(self.inverse_vocab.get(int(id), "") for id in token_ids if int(id) not in special)


# ============ MODEL (must match Colab exactly) ============
@dataclass
class Config:
    vocab_size: int = 8000
    embed_dim: int = 384
    num_heads: int = 6
    num_layers: int = 6
    max_seq_len: int = 512
    ffn_dim: int = 1536
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.embed_dim // config.num_heads
        self.scale = math.sqrt(self.head_dim)
        self.qkv = nn.Linear(config.embed_dim, 3 * config.embed_dim)
        self.out_proj = nn.Linear(config.embed_dim, config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)
        mask = torch.triu(torch.ones(config.max_seq_len, config.max_seq_len), diagonal=1)
        self.register_buffer('mask', mask.masked_fill(mask == 1, float('-inf')))

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1)) / self.scale
        attn = attn + self.mask[:T, :T]
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.embed_dim)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(config.embed_dim, config.ffn_dim),
            nn.GELU(),
            nn.Linear(config.ffn_dim, config.embed_dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class FinanceGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.embed_dim)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.ln_f = nn.LayerNorm(config.embed_dim)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)

    def forward(self, input_ids):
        B, T = input_ids.shape
        pos = torch.arange(0, T, device=input_ids.device).unsqueeze(0)
        x = self.dropout(self.token_emb(input_ids) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=50, temperature=0.7, top_k=30):
        self.eval()
        for _ in range(max_new_tokens):
            input_crop = input_ids[:, -self.config.max_seq_len:]
            logits = self(input_crop)[:, -1, :] / temperature

            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)

            if next_token.item() == 3:
                break

        return input_ids


# ============ LOAD & RUN ============
print("Loading model...")

tokenizer = BPETokenizer()
tokenizer.load("checkpoints/tokenizer.json")

config = Config()
model = FinanceGPT(config)

FinanceGPTConfig = Config  # checkpoint was saved with this class name
checkpoint = torch.load("checkpoints/best.pt", map_location="cpu", weights_only=False)
model.load_state_dict(checkpoint['model'])
model.eval()

print(f"Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")


def generate(prompt, max_tokens=60):
    input_ids = [2] + tokenizer.encode(prompt)
    input_tensor = torch.tensor([input_ids])
    output = model.generate(input_tensor, max_new_tokens=max_tokens, temperature=0.3, top_k=10)
    return tokenizer.decode(output[0].tolist())


# Interactive mode
if __name__ == "__main__":
    print("\n" + "="*50)
    print("FinanceGPT Ready")
    print("="*50 + "\n")

    while True:
        prompt = input("Enter prompt (or 'quit'): ")
        if prompt.lower() == 'quit':
            break
        print(f"Output: {generate(prompt)}\n")