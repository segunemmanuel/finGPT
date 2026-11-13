"""
Multi-Head Causal Self-Attention - the core of the transformer.

    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k) + mask) V

- Q (Query): "What am I looking for?"
- K (Key):   "What do I contain?"
- V (Value): "What information do I carry?"

Q, K and V come from a single fused projection (`qkv`), which is one matmul
instead of three. The causal mask stops position i from attending to j > i.

Two code paths compute the same thing:
- an explicit "from scratch" path (used when attention weights are requested,
  or when `use_sdpa=False`), and
- PyTorch's fused `scaled_dot_product_attention`, which is much faster and
  lighter on memory and is used by default for training and inference.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """
    Causal multi-head self-attention.

    Causal mask (1 = may attend, 0 = masked):

        Position:  0  1  2  3  4
        0 (The)     [1  0  0  0  0]
        1 (Q3)      [1  1  0  0  0]
        2 (revenue) [1  1  1  0  0]
        3 (was)     [1  1  1  1  0]
        4 (strong)  [1  1  1  1  1]
    """

    def __init__(
        self,
        embed_dim: int = 384,
        num_heads: int = 6,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        use_sdpa: bool = True,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = math.sqrt(self.head_dim)
        self.dropout_p = dropout
        self.use_sdpa = use_sdpa and hasattr(F, "scaled_dot_product_attention")

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Boolean lower-triangular mask: True = may attend. Not saved in the
        # state dict, because it is fully determined by max_seq_len.
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

        self.attention_weights: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, store_attention: bool = False) -> torch.Tensor:
        B, T, C = x.shape

        # (B, T, 3C) -> 3 x (B, heads, T, head_dim)
        qkv = self.qkv(x).view(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)

        if self.use_sdpa and not store_attention:
            out = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=True,
            )
        else:
            scores = (q @ k.transpose(-2, -1)) / self.scale            # (B, h, T, T)
            scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
            weights = F.softmax(scores, dim=-1)
            if store_attention:
                self.attention_weights = weights.detach()
            out = self.attn_dropout(weights) @ v                       # (B, h, T, d)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(out))


def visualize_attention(attention_weights: torch.Tensor, tokens: list, head: int = 0) -> str:
    """ASCII heat map of one head's attention weights (batch item 0)."""
    weights = attention_weights[0, head].cpu()
    lines = [f"\nAttention Visualization (Head {head}):\n",
             "       " + " ".join(f"{t[:6]:>6}" for t in tokens)]
    for i, token in enumerate(tokens):
        row = f"{token[:6]:>6} "
        for j in range(len(tokens)):
            w = float(weights[i, j])
            char = "██" if w > 0.5 else "▓▓" if w > 0.2 else "▒▒" if w > 0.1 else "░░" if w > 0.05 else "  "
            row += f"   {char}  "
        lines.append(row)
    return "\n".join(lines)


if __name__ == "__main__":
    torch.manual_seed(0)
    attn = CausalSelfAttention(embed_dim=64, num_heads=4, dropout=0.0, max_seq_len=32).eval()
    x = torch.randn(1, 6, 64)
    out = attn(x, store_attention=True)
    print(f"Input {tuple(x.shape)} -> output {tuple(out.shape)}")
    print(visualize_attention(attn.attention_weights, ["The", "Q3", "revenue", "was", "very", "strong"]))
    fast = attn(x)
    print(f"\nSDPA matches explicit path: {torch.allclose(out, fast, atol=1e-5)}")
