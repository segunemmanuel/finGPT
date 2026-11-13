"""
FinanceGPT - decoder-only (GPT-style) transformer.

    Input IDs
        │
    Token embedding + learned position embedding
        │
    N x TransformerBlock  (pre-LayerNorm: LN -> attention -> +residual,
        │                                 LN -> FFN       -> +residual)
    Final LayerNorm
        │
    LM head  -> logits over the vocabulary

Parameter names (`token_emb`, `pos_emb`, `blocks.N.attn.qkv`, `ln_f`, ...)
match the checkpoints trained in Colab, so those load directly. Older
checkpoints from the previous `src/` layout (`token_embedding`, separate
`q_proj`/`k_proj`/`v_proj`, ...) are converted by `load_checkpoint`.
"""

import pickle
import types
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import CausalSelfAttention


@dataclass
class FinanceGPTConfig:
    """Model hyperparameters. Defaults match the published checkpoint (~17M params)."""
    vocab_size: int = 8000
    embed_dim: int = 384
    num_heads: int = 6
    num_layers: int = 6
    max_seq_len: int = 512
    ffn_dim: int = 1536
    dropout: float = 0.1
    use_sdpa: bool = True     # fused attention kernel (identical math, faster)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FinanceGPTConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


class FeedForward(nn.Module):
    """Position-wise FFN: GELU(x W1 + b1) W2 + b2."""

    def __init__(self, embed_dim: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        # Index layout (0 = up, 2 = down) matches existing checkpoints
        self.net = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-LayerNorm transformer block with residual connections."""

    def __init__(self, config: FinanceGPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.embed_dim)
        self.attn = CausalSelfAttention(
            embed_dim=config.embed_dim,
            num_heads=config.num_heads,
            dropout=config.dropout,
            max_seq_len=config.max_seq_len,
            use_sdpa=config.use_sdpa,
        )
        self.ln2 = nn.LayerNorm(config.embed_dim)
        self.ffn = FeedForward(config.embed_dim, config.ffn_dim, config.dropout).net

    def forward(self, x: torch.Tensor, store_attention: bool = False) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), store_attention=store_attention)
        x = x + self.ffn(self.ln2(x))
        return x


class FinanceGPT(nn.Module):
    """A small GPT for financial text."""

    def __init__(self, config: FinanceGPTConfig):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.embed_dim)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.ln_f = nn.LayerNorm(config.embed_dim)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        # GPT-2: scale residual output projections by 1/sqrt(2 * num_layers)
        for name, p in self.named_parameters():
            if name.endswith("attn.out_proj.weight") or name.endswith("ffn.2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / (2 * config.num_layers) ** 0.5)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        store_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            input_ids: (B, T) token ids.
            targets:   (B, T) next-token ids, already aligned so that
                       targets[:, t] is the token that follows input_ids[:, t].
                       Positions set to -100 are ignored.
        Returns:
            (logits, loss) - loss is None when targets is None.
        """
        B, T = input_ids.shape
        if T > self.config.max_seq_len:
            raise ValueError(f"Sequence length {T} exceeds maximum {self.config.max_seq_len}")

        pos = torch.arange(T, device=input_ids.device)
        x = self.dropout(self.token_emb(input_ids) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x, store_attention=store_attention)
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 1.0,
        eos_id: Optional[int] = 3,
        repetition_penalty: float = 1.0,
    ) -> torch.Tensor:
        """
        Autoregressive sampling.

        temperature <= 0 means greedy decoding. top_k <= 0 and top_p >= 1
        disable those filters. repetition_penalty > 1 discourages repeating
        tokens already in the context (CTRL-style).
        """
        was_training = self.training
        self.eval()
        finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)

        for _ in range(max_new_tokens):
            context = input_ids[:, -self.config.max_seq_len:]
            logits, _ = self(context)
            logits = logits[:, -1, :].float()

            if repetition_penalty != 1.0:
                prev = torch.gather(logits, 1, context)
                prev = torch.where(prev > 0, prev / repetition_penalty, prev * repetition_penalty)
                logits.scatter_(1, context, prev)

            if temperature <= 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k > 0:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                if top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                    cum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    remove = cum > top_p
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False
                    logits = logits.masked_fill(remove.scatter(1, sorted_idx, remove), float("-inf"))
                next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

            if eos_id is not None:
                # Sequences that already finished keep emitting EOS
                next_token = torch.where(finished.unsqueeze(1), torch.full_like(next_token, eos_id), next_token)
                finished |= next_token.squeeze(1) == eos_id

            input_ids = torch.cat([input_ids, next_token], dim=1)
            if eos_id is not None and bool(finished.all()):
                break

        self.train(was_training)
        return input_ids


# ---------------------------------------------------------------------------
# Checkpoint I/O
# ---------------------------------------------------------------------------

class _LenientUnpickler(pickle.Unpickler):
    """
    Older checkpoints pickled the config *object* (often defined in a Colab
    notebook's __main__), so a plain torch.load fails unless that exact class
    is importable. Map any such config class to a SimpleNamespace instead.
    """

    def find_class(self, module, name):
        if name in ("FinanceGPTConfig", "Config") or module == "__main__":
            try:
                return super().find_class(module, name)
            except (AttributeError, ModuleNotFoundError, ImportError):
                return _ConfigStub
        return super().find_class(module, name)


class _ConfigStub(types.SimpleNamespace):
    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {})


_lenient_pickle = types.ModuleType("_lenient_pickle")
_lenient_pickle.Unpickler = _LenientUnpickler
_lenient_pickle.load = pickle.load
_lenient_pickle.loads = pickle.loads
_lenient_pickle.__dict__["Pickler"] = pickle.Pickler


def _config_to_dict(cfg: Any) -> Dict[str, Any]:
    if cfg is None:
        return {}
    if isinstance(cfg, dict):
        return dict(cfg)
    return dict(vars(cfg))


def convert_legacy_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Convert state dicts from the old src/ layout to the current names."""
    if "token_embedding.weight" not in sd:
        return sd
    out: Dict[str, torch.Tensor] = {}
    rename = {
        "token_embedding.": "token_emb.",
        "position_embedding.": "pos_emb.",
        "ln_final.": "ln_f.",
        ".attention.out_proj.": ".attn.out_proj.",
        ".ffn.net.": ".ffn.",
    }
    for k, v in sd.items():
        if any(s in k for s in (".q_proj.", ".k_proj.", ".v_proj.", "causal_mask")):
            continue
        nk = k
        for a, b in rename.items():
            nk = nk.replace(a, b)
        out[nk] = v
    layer = 0
    while f"blocks.{layer}.attention.q_proj.weight" in sd:
        p = f"blocks.{layer}.attention."
        for kind in ("weight", "bias"):
            out[f"blocks.{layer}.attn.qkv.{kind}"] = torch.cat(
                [sd[p + f"{n}_proj.{kind}"] for n in ("q", "k", "v")], dim=0
            )
        layer += 1
    return out


def infer_config(sd: Dict[str, torch.Tensor], saved: Dict[str, Any]) -> FinanceGPTConfig:
    """Build a config from saved values, falling back to tensor shapes."""
    cfg = FinanceGPTConfig.from_dict(saved)
    vocab, dim = sd["token_emb.weight"].shape
    cfg.vocab_size, cfg.embed_dim = int(vocab), int(dim)
    cfg.max_seq_len = int(sd["pos_emb.weight"].shape[0])
    cfg.ffn_dim = int(sd["blocks.0.ffn.0.weight"].shape[0])
    cfg.num_layers = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
    if cfg.embed_dim % cfg.num_heads != 0:
        raise ValueError(f"num_heads={cfg.num_heads} does not divide embed_dim={cfg.embed_dim}")
    return cfg


def load_checkpoint(
    path: Union[str, Path], device: Union[str, torch.device] = "cpu"
) -> Tuple[FinanceGPT, Dict[str, Any]]:
    """
    Load any FinanceGPT checkpoint (current, Colab-trained, or legacy src/).

    Returns (model in eval mode, raw checkpoint dict).
    """
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except Exception:
        ckpt = torch.load(path, map_location=device, weights_only=False,
                          pickle_module=_lenient_pickle)

    sd = ckpt.get("model", ckpt)
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}  # torch.compile prefix
    sd = convert_legacy_state_dict(sd)
    sd = {k: v for k, v in sd.items() if not k.endswith(".attn.mask")}  # old saved mask buffer

    config = infer_config(sd, _config_to_dict(ckpt.get("config")))
    model = FinanceGPT(config)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, ckpt


def save_checkpoint(path: Union[str, Path], model: FinanceGPT, **extra: Any) -> None:
    """Save weights + config as plain data (loadable with weights_only=True)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": model.config.to_dict(), **extra}, path)


if __name__ == "__main__":
    config = FinanceGPTConfig()
    model = FinanceGPT(config)
    print(f"FinanceGPT: {model.num_parameters():,} parameters")
    x = torch.randint(0, config.vocab_size, (2, 64))
    logits, loss = model(x, targets=x)
    print(f"logits {tuple(logits.shape)}, loss {loss.item():.3f} (≈ ln(vocab) = {torch.log(torch.tensor(8000.)):.3f})")
    out = model.generate(torch.tensor([[2, 100, 200]]), max_new_tokens=10)
    print(f"generated ids: {out[0].tolist()}")
