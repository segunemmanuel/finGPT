"""
FinanceGPT - Complete Transformer Model

Architecture (GPT-style decoder-only transformer):

    Input IDs
        │
        ▼
    ┌─────────────────┐
    │ Token Embedding │ ──► Convert token IDs to vectors
    │ + Pos Embedding │ ──► Add position information
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │                 │
    │  Transformer    │ ──► 6 layers of:
    │  Blocks (x6)    │     - Multi-head attention
    │                 │     - Feed-forward network
    └────────┬────────┘     - Layer norm + residual
             │
             ▼
    ┌─────────────────┐
    │   Layer Norm    │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │   LM Head       │ ──► Project back to vocabulary
    └────────┬────────┘
             │
             ▼
      Logits (vocab_size)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass
from typing import Optional, Tuple

from model.attention import CausalSelfAttention


@dataclass
class FinanceGPTConfig:
    """
    Model configuration - all hyperparameters in one place.
    
    This ~12M parameter model is designed to:
    - Train on CPU in reasonable time
    - Learn meaningful representations of financial text
    - Serve as an educational implementation
    """
    # Vocabulary
    vocab_size: int = 8000          # BPE vocabulary size
    
    # Model dimensions
    embed_dim: int = 256            # Embedding dimension
    num_heads: int = 8              # Attention heads (embed_dim / num_heads = 32)
    num_layers: int = 6             # Transformer blocks
    
    # Sequence length
    max_seq_len: int = 512          # Maximum context window
    
    # Feed-forward network
    ffn_dim: int = 1024             # FFN hidden dimension (4x embed_dim)
    
    # Regularization
    dropout: float = 0.1            # Dropout probability
    
    # Training
    learning_rate: float = 3e-4     # Adam learning rate
    weight_decay: float = 0.01      # L2 regularization
    
    def __post_init__(self):
        """Calculate and print model size."""
        # Rough parameter count
        embed_params = self.vocab_size * self.embed_dim  # Token embeddings
        pos_params = self.max_seq_len * self.embed_dim   # Position embeddings
        
        # Per transformer block
        attn_params = 4 * self.embed_dim * self.embed_dim  # Q, K, V, Out projections
        ffn_params = 2 * self.embed_dim * self.ffn_dim      # Up and down projections
        layer_params = attn_params + ffn_params
        
        total_params = embed_params + pos_params + (layer_params * self.num_layers)
        
        print(f"FinanceGPT Config:")
        print(f"  Vocab size:    {self.vocab_size:,}")
        print(f"  Embed dim:     {self.embed_dim}")
        print(f"  Layers:        {self.num_layers}")
        print(f"  Attention heads: {self.num_heads}")
        print(f"  Context window: {self.max_seq_len}")
        print(f"  Est. parameters: {total_params:,} (~{total_params/1e6:.1f}M)")


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network
    
    Applied to each position independently:
    FFN(x) = GELU(xW₁ + b₁)W₂ + b₂
    
    This is where most of the "knowledge" is stored in transformers.
    The attention mechanism routes information; FFN processes it.
    """
    
    def __init__(self, embed_dim: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),  # Smoother than ReLU, used in GPT-2/3
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(dropout),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """
    Single Transformer Block (Pre-LayerNorm variant)
    
    Structure:
        x ─────────────────────────┐
        │                          │ (Residual connection)
        ▼                          │
    ┌─────────┐                    │
    │LayerNorm│                    │
    └────┬────┘                    │
         │                         │
         ▼                         │
    ┌─────────┐                    │
    │Attention│                    │
    └────┬────┘                    │
         │                         │
         ▼                         │
        (+) ◄──────────────────────┘
         │
         ├─────────────────────────┐
         │                         │ (Residual connection)
         ▼                         │
    ┌─────────┐                    │
    │LayerNorm│                    │
    └────┬────┘                    │
         │                         │
         ▼                         │
    ┌─────────┐                    │
    │   FFN   │                    │
    └────┬────┘                    │
         │                         │
         ▼                         │
        (+) ◄──────────────────────┘
         │
         ▼
       Output
    
    Key insights:
    - Residual connections allow gradients to flow easily
    - LayerNorm stabilizes training
    - Pre-norm (norm before attention) is more stable than post-norm
    """
    
    def __init__(self, config: FinanceGPTConfig):
        super().__init__()
        
        self.ln1 = nn.LayerNorm(config.embed_dim)
        self.attention = CausalSelfAttention(
            embed_dim=config.embed_dim,
            num_heads=config.num_heads,
            dropout=config.dropout,
            max_seq_len=config.max_seq_len
        )
        
        self.ln2 = nn.LayerNorm(config.embed_dim)
        self.ffn = FeedForward(
            embed_dim=config.embed_dim,
            ffn_dim=config.ffn_dim,
            dropout=config.dropout
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Attention with residual
        x = x + self.attention(self.ln1(x))
        # FFN with residual
        x = x + self.ffn(self.ln2(x))
        return x


class FinanceGPT(nn.Module):
    """
    FinanceGPT - A small GPT for financial text.
    
    This is a decoder-only transformer (like GPT, not BERT).
    It predicts the next token given previous tokens.
    
    Training objective:
        Given: "Apple reported quarterly revenue of"
        Predict: "$89.5 billion"
        
    For finance tasks:
    - Sentiment: Add special prompt structure
    - Q&A: Use <SEP> token between question and answer
    - Summarization: Prompt engineering
    """
    
    def __init__(self, config: FinanceGPTConfig):
        super().__init__()
        
        self.config = config
        
        # Token embeddings - learn a vector for each vocabulary token
        self.token_embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        
        # Position embeddings - learn a vector for each position
        # (Could use sinusoidal, but learned works well for shorter sequences)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.embed_dim)
        
        # Dropout on embeddings
        self.dropout = nn.Dropout(config.dropout)
        
        # Stack of transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.num_layers)
        ])
        
        # Final layer norm
        self.ln_final = nn.LayerNorm(config.embed_dim)
        
        # Language model head - project back to vocabulary
        # Note: Could tie weights with token_embedding for fewer params
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        
        # Initialize weights
        self.apply(self._init_weights)
        
        # Count parameters
        n_params = sum(p.numel() for p in self.parameters())
        print(f"FinanceGPT initialized with {n_params:,} parameters ({n_params/1e6:.2f}M)")
    
    def _init_weights(self, module):
        """Initialize weights using GPT-2 scheme."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
    
    def forward(
        self, 
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.
        
        Args:
            input_ids: Token IDs, shape (batch_size, seq_len)
            targets: Target token IDs for loss computation
            
        Returns:
            logits: Predictions, shape (batch_size, seq_len, vocab_size)
            loss: Cross-entropy loss if targets provided
        """
        batch_size, seq_len = input_ids.shape
        
        assert seq_len <= self.config.max_seq_len, \
            f"Sequence length {seq_len} exceeds maximum {self.config.max_seq_len}"
        
        # Get position indices
        positions = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0)
        
        # Embed tokens and positions
        token_emb = self.token_embedding(input_ids)      # (batch, seq, embed)
        pos_emb = self.position_embedding(positions)      # (1, seq, embed)
        
        # Combine and apply dropout
        x = self.dropout(token_emb + pos_emb)
        
        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Final layer norm
        x = self.ln_final(x)
        
        # Project to vocabulary
        logits = self.lm_head(x)  # (batch, seq, vocab_size)
        
        # Compute loss if targets provided
        loss = None
        if targets is not None:
            # Flatten for cross-entropy
            # Shift: predict next token (logits[:-1] predicts targets[1:])
            loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, self.config.vocab_size),
                targets[:, 1:].contiguous().view(-1),
                ignore_index=0  # Ignore padding
            )
        
        return logits, loss
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
    ) -> torch.Tensor:
        """
        Generate text autoregressively.
        
        Args:
            input_ids: Starting tokens (prompt)
            max_new_tokens: How many tokens to generate
            temperature: Higher = more random (0.0 = greedy)
            top_k: Only sample from top k tokens
            top_p: Nucleus sampling threshold
            
        Returns:
            Generated token IDs
        """
        self.eval()
        
        for _ in range(max_new_tokens):
            # Crop to max sequence length
            input_cropped = input_ids[:, -self.config.max_seq_len:]
            
            # Forward pass
            logits, _ = self(input_cropped)
            
            # Get logits for last position
            logits = logits[:, -1, :] / temperature
            
            # Top-k filtering
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                # Remove tokens with cumulative prob above threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = float('-inf')
            
            # Sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append
            input_ids = torch.cat([input_ids, next_token], dim=1)
            
            # Stop at EOS (token id 3)
            if next_token.item() == 3:
                break
        
        return input_ids


# Test the model
if __name__ == "__main__":
    print("=" * 60)
    print("FINANCEGPT MODEL TEST")
    print("=" * 60)
    
    # Create config and model
    config = FinanceGPTConfig()
    model = FinanceGPT(config)
    
    # Create dummy input
    batch_size = 4
    seq_len = 128
    
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    print(f"\nInput shape: {input_ids.shape}")
    
    # Forward pass
    logits, loss = model(input_ids, targets)
    
    print(f"Output logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
    
    # Test generation
    print("\n" + "=" * 60)
    print("GENERATION TEST")
    print("=" * 60)
    
    prompt = torch.tensor([[2, 100, 200, 300]])  # <BOS> + some tokens
    print(f"\nPrompt shape: {prompt.shape}")
    
    generated = model.generate(prompt, max_new_tokens=20, temperature=1.0)
    print(f"Generated shape: {generated.shape}")
    print(f"Generated tokens: {generated[0].tolist()}")
