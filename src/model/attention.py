"""
Multi-Head Self-Attention - The core of transformers

This is where the magic happens. Attention allows the model to:
- Look at ALL positions in the sequence simultaneously
- Learn WHICH positions are relevant to each other
- "Revenue increased" -> model learns "increased" relates to "revenue"

Key insight: Attention computes a weighted sum of values, where weights
are determined by how relevant each position is (query-key similarity).

Math:
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
    
    Where:
    - Q (Query): "What am I looking for?"
    - K (Key): "What do I contain?"
    - V (Value): "What information do I have?"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention
    
    Instead of one attention function, we use multiple "heads" that can
    each learn different relationships:
    - Head 1 might learn syntax (subject-verb agreement)
    - Head 2 might learn semantics (revenue-growth relationship)
    - Head 3 might learn numerical relationships
    
    Args:
        embed_dim: Size of embeddings (256 for our model)
        num_heads: Number of attention heads (8)
        dropout: Dropout probability
    """
    
    def __init__(
        self, 
        embed_dim: int = 256, 
        num_heads: int = 8, 
        dropout: float = 0.1
    ):
        super().__init__()
        
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads  # 256 / 8 = 32 per head
        self.scale = math.sqrt(self.head_dim)   # For numerical stability
        
        # Linear projections for Q, K, V
        # These are the learnable parameters that transform input
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        
        # Output projection (combines all heads)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        
        # For storing attention weights (useful for visualization)
        self.attention_weights: Optional[torch.Tensor] = None
    
    def forward(
        self, 
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        store_attention: bool = False
    ) -> torch.Tensor:
        """
        Forward pass of multi-head attention.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim)
            mask: Causal mask to prevent attending to future tokens
            store_attention: Whether to store attention weights for visualization
            
        Returns:
            Output tensor of shape (batch_size, seq_len, embed_dim)
        """
        batch_size, seq_len, _ = x.shape
        
        # Step 1: Project input to Q, K, V
        # Shape: (batch_size, seq_len, embed_dim)
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)
        
        # Step 2: Reshape for multi-head attention
        # Shape: (batch_size, num_heads, seq_len, head_dim)
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Step 3: Compute attention scores
        # QK^T / sqrt(d_k)
        # Shape: (batch_size, num_heads, seq_len, seq_len)
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        # Step 4: Apply causal mask (for autoregressive generation)
        # This prevents the model from "cheating" by looking at future tokens
        if mask is not None:
            # mask is (seq_len, seq_len) with -inf for positions to mask
            attention_scores = attention_scores + mask
        
        # Step 5: Softmax to get attention weights
        # Each row sums to 1 (probability distribution over positions)
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        if store_attention:
            self.attention_weights = attention_weights.detach()
        
        # Step 6: Apply attention to values
        # Shape: (batch_size, num_heads, seq_len, head_dim)
        output = torch.matmul(attention_weights, V)
        
        # Step 7: Concatenate heads and project
        # Shape: (batch_size, seq_len, embed_dim)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        output = self.out_proj(output)
        
        return output


class CausalSelfAttention(MultiHeadAttention):
    """
    Causal (masked) self-attention for autoregressive models.
    
    In language modeling, we can only attend to previous tokens, not future ones.
    This mask ensures that position i can only attend to positions <= i.
    
    Visualization of the causal mask (1 = can attend, 0 = masked):
    
        Position:  0  1  2  3  4
        Token:    The Q3 revenue was strong
        
        0 (The)     [1  0  0  0  0]  <- "The" can only see itself
        1 (Q3)      [1  1  0  0  0]  <- "Q3" sees "The" and itself
        2 (revenue) [1  1  1  0  0]  <- "revenue" sees "The", "Q3", itself
        3 (was)     [1  1  1  1  0]  <- "was" sees all previous + itself
        4 (strong)  [1  1  1  1  1]  <- "strong" sees everything
    """
    
    def __init__(
        self, 
        embed_dim: int = 256, 
        num_heads: int = 8, 
        dropout: float = 0.1,
        max_seq_len: int = 512
    ):
        super().__init__(embed_dim, num_heads, dropout)
        
        # Pre-compute causal mask
        # Register as buffer (not a parameter, but saved with model)
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        self.register_buffer('causal_mask', mask)
    
    def forward(
        self, 
        x: torch.Tensor,
        store_attention: bool = False
    ) -> torch.Tensor:
        """Forward with automatic causal masking."""
        seq_len = x.size(1)
        mask = self.causal_mask[:seq_len, :seq_len]
        return super().forward(x, mask=mask, store_attention=store_attention)


def visualize_attention(
    attention_weights: torch.Tensor,
    tokens: list,
    head: int = 0
) -> str:
    """
    Create ASCII visualization of attention weights.
    
    Useful for understanding what the model is "paying attention to".
    """
    # Get attention for specific head
    # Shape: (seq_len, seq_len)
    weights = attention_weights[0, head].cpu().numpy()
    
    lines = ["\nAttention Visualization (Head {}):\n".format(head)]
    lines.append("    " + " ".join([f"{t[:6]:>6}" for t in tokens]))
    
    for i, token in enumerate(tokens):
        row = f"{token[:6]:>6} "
        for j in range(len(tokens)):
            # Convert weight to visual intensity
            w = weights[i, j]
            if w > 0.5:
                char = "██"
            elif w > 0.2:
                char = "▓▓"
            elif w > 0.1:
                char = "▒▒"
            elif w > 0.05:
                char = "░░"
            else:
                char = "  "
            row += f" {char}   "
        lines.append(row)
    
    return "\n".join(lines)


# Test the attention mechanism
if __name__ == "__main__":
    print("=" * 60)
    print("MULTI-HEAD ATTENTION TEST")
    print("=" * 60)
    
    # Create attention layer
    attention = CausalSelfAttention(
        embed_dim=256,
        num_heads=8,
        dropout=0.0,  # No dropout for testing
        max_seq_len=512
    )
    
    # Create dummy input (batch_size=2, seq_len=10, embed_dim=256)
    batch_size = 2
    seq_len = 10
    embed_dim = 256
    
    x = torch.randn(batch_size, seq_len, embed_dim)
    
    print(f"\nInput shape:  {x.shape}")
    
    # Forward pass
    output = attention(x, store_attention=True)
    
    print(f"Output shape: {output.shape}")
    
    # Check causality - attention should be lower triangular
    print("\n" + "=" * 60)
    print("CAUSAL MASK VERIFICATION")
    print("=" * 60)
    
    attn = attention.attention_weights[0, 0].numpy()  # First batch, first head
    print("\nAttention matrix (should be lower triangular):")
    print("(Rows = queries, Cols = keys)")
    print("Non-zero values only in lower triangle = CORRECT\n")
    
    # Print simplified view
    for i in range(min(6, seq_len)):
        row = ""
        for j in range(min(6, seq_len)):
            if attn[i, j] > 0.01:
                row += " ✓ "
            else:
                row += " · "
        print(f"  Position {i}: {row}")
    
    print("\n✓ = attending, · = masked")
    print("\nNote: Each position only attends to itself and previous positions.")
    print("This is how autoregressive models work - they can't 'see' the future!")
