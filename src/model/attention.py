"""
Multi-Head Causal Self-Attention - the core of the transformer.

    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k) + mask) V

- Q (Query): "What am I looking for?"
- K (Key):   "What do I contain?"
- V (Value): "What information do I carry?"

Q, K and V come from one fused projection (`qkv`). The causal mask stops
position i from attending to j > i.

Extras:
- Rotary position embeddings (RoPE): instead of adding a position vector to
  the input, rotate each (q, k) pair of dimensions by an angle proportional
  to the position. The q·k dot product then depends only on the *relative*
  distance between tokens.
- KV cache: during generation, keys/values of earlier tokens are kept, so
  each new token costs one position of compute instead of the whole prefix.
- Two code paths compute the same thing: an explicit "from scratch" path
  (used when attention weights are requested or `use_sdpa=False`) and
  PyTorch's fused `scaled_dot_product_attention` (faster, default).
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

KVCache = Tuple[torch.Tensor, torch.Tensor]


class RotaryEmbedding(nn.Module):
    """Precomputed cos/sin tables for RoPE (Su et al., 2021)."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, "RoPE needs an even head_dim"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        angles = torch.outer(torch.arange(max_seq_len).float(), inv_freq)   # (T, d/2)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """x: (B, heads, T, head_dim) -> rotated x."""
        T = x.size(-2)
        cos = self.cos[start_pos:start_pos + T].to(x.dtype)
        sin = self.sin[start_pos:start_pos + T].to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.flatten(-2)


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
        rope: bool = False,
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
        self.rotary = RotaryEmbedding(self.head_dim, max_seq_len) if rope else None

        # Boolean lower-triangular mask: True = may attend. Not saved.
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

        self.attention_weights: Optional[torch.Tensor] = None

    def forward(
        self,
        x: torch.Tensor,
        store_attention: bool = False,
        past_kv: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        B, T, C = x.shape
        past_len = 0 if past_kv is None else past_kv[0].size(2)

        qkv = self.qkv(x).view(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)                       # each (B, h, T, d)

        if self.rotary is not None:
            q = self.rotary(q, start_pos=past_len)
            k = self.rotary(k, start_pos=past_len)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present = (k, v) if use_cache else None
        S = k.size(2)                                               # total key length

        # Query i (absolute position past_len + i) may see keys 0..past_len + i
        mask = self.causal_mask[past_len:past_len + T, :S]

        if self.use_sdpa and not store_attention:
            if past_len == 0:
                out = F.scaled_dot_product_attention(
                    q, k, v, dropout_p=self.dropout_p if self.training else 0.0, is_causal=True)
            else:
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, dropout_p=self.dropout_p if self.training else 0.0)
        else:
            scores = (q @ k.transpose(-2, -1)) / self.scale        # (B, h, T, S)
            scores = scores.masked_fill(~mask, float("-inf"))
            weights = F.softmax(scores, dim=-1)
            if store_attention:
                self.attention_weights = weights.detach()
            out = self.attn_dropout(weights) @ v

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(out)), present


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
    attn = CausalSelfAttention(embed_dim=64, num_heads=4, dropout=0.0, max_seq_len=32, rope=True).eval()
    x = torch.randn(1, 6, 64)
    out, _ = attn(x, store_attention=True)
    print(f"Input {tuple(x.shape)} -> output {tuple(out.shape)}")
    print(visualize_attention(attn.attention_weights, ["The", "Q3", "revenue", "was", "very", "strong"]))
    fast, _ = attn(x)
    print(f"\nSDPA matches explicit path: {torch.allclose(out, fast, atol=1e-5)}")
