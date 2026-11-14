"""
FinanceGPT - decoder-only (GPT-style) transformer.

    Input IDs
        │
    Token embedding (+ learned position embedding, unless RoPE is used)
        │
    N x TransformerBlock  (pre-norm: Norm -> attention -> +residual,
        │                            Norm -> FFN       -> +residual)
    Final norm
        │
    LM head (optionally tied to the token embedding) -> logits

Architecture options (all in FinanceGPTConfig):
    pos_encoding  "rope" | "learned"      rotary vs. learned absolute positions
    norm          "rmsnorm" | "layernorm"
    ffn_type      "swiglu" | "gelu"
    tie_weights   share token embedding and LM head (saves vocab*dim params)

New models default to the modern choices (RoPE, RMSNorm, SwiGLU, tied).
Older checkpoints are detected from their weights and load with the
original GPT-2-style settings. Parameter names (`token_emb`,
`blocks.N.attn.qkv`, `ln_f`, ...) match the Colab-trained checkpoints.
"""

import pickle
import types
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import CausalSelfAttention, KVCache


@dataclass
class FinanceGPTConfig:
    """Model hyperparameters. Defaults give a ~13.7M-parameter modern model."""
    vocab_size: int = 8000
    embed_dim: int = 384
    num_heads: int = 6
    num_layers: int = 6
    max_seq_len: int = 512
    ffn_dim: int = 1024             # hidden size of the feed-forward network
    dropout: float = 0.1
    use_sdpa: bool = True           # fused attention kernel (identical math, faster)
    pos_encoding: str = "rope"      # "rope" | "learned"
    norm: str = "rmsnorm"           # "rmsnorm" | "layernorm"
    ffn_type: str = "swiglu"        # "swiglu" | "gelu"
    tie_weights: bool = True

    def __post_init__(self):
        if self.pos_encoding not in ("rope", "learned"):
            raise ValueError(f"pos_encoding must be 'rope' or 'learned', got {self.pos_encoding!r}")
        if self.norm not in ("rmsnorm", "layernorm"):
            raise ValueError(f"norm must be 'rmsnorm' or 'layernorm', got {self.norm!r}")
        if self.ffn_type not in ("swiglu", "gelu"):
            raise ValueError(f"ffn_type must be 'swiglu' or 'gelu', got {self.ffn_type!r}")

    @classmethod
    def legacy(cls, **overrides) -> "FinanceGPTConfig":
        """The original GPT-2-style architecture (matches the Colab checkpoint)."""
        base = dict(ffn_dim=1536, pos_encoding="learned", norm="layernorm",
                    ffn_type="gelu", tie_weights=False)
        return cls(**{**base, **overrides})

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FinanceGPTConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


class RMSNorm(nn.Module):
    """Root-mean-square norm: x / rms(x) * g. No mean-centring, no bias."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


class SwiGLU(nn.Module):
    """FFN(x) = W2( SiLU(W1 x) * W3 x ) - gated FFN used by LLaMA/PaLM."""

    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.w1 = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


def gelu_ffn(embed_dim: int, hidden_dim: int, dropout: float = 0.1) -> nn.Sequential:
    """GELU(x W1 + b1) W2 + b2. Index layout (0 = up, 2 = down) matches old checkpoints."""
    return nn.Sequential(
        nn.Linear(embed_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, embed_dim),
        nn.Dropout(dropout),
    )


def make_norm(config: FinanceGPTConfig) -> nn.Module:
    return RMSNorm(config.embed_dim) if config.norm == "rmsnorm" else nn.LayerNorm(config.embed_dim)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block with residual connections."""

    def __init__(self, config: FinanceGPTConfig):
        super().__init__()
        self.ln1 = make_norm(config)
        self.attn = CausalSelfAttention(
            embed_dim=config.embed_dim,
            num_heads=config.num_heads,
            dropout=config.dropout,
            max_seq_len=config.max_seq_len,
            use_sdpa=config.use_sdpa,
            rope=config.pos_encoding == "rope",
        )
        self.ln2 = make_norm(config)
        if config.ffn_type == "swiglu":
            self.ffn = SwiGLU(config.embed_dim, config.ffn_dim, config.dropout)
        else:
            self.ffn = gelu_ffn(config.embed_dim, config.ffn_dim, config.dropout)

    def forward(self, x, store_attention=False, past_kv=None, use_cache=False):
        a, present = self.attn(self.ln1(x), store_attention=store_attention,
                               past_kv=past_kv, use_cache=use_cache)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x, present


class FinanceGPT(nn.Module):
    """A small GPT for financial text."""

    def __init__(self, config: FinanceGPTConfig):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.embed_dim)
        self.pos_emb = (nn.Embedding(config.max_seq_len, config.embed_dim)
                        if config.pos_encoding == "learned" else None)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.ln_f = make_norm(config)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        # GPT-2: scale residual output projections by 1/sqrt(2 * num_layers)
        for name, p in self.named_parameters():
            if name.endswith(("attn.out_proj.weight", "ffn.2.weight", "ffn.w2.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / (2 * config.num_layers) ** 0.5)
        if config.tie_weights:
            self.lm_head.weight = self.token_emb.weight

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
        """Unique parameters (a tied embedding/head is counted once)."""
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        store_attention: bool = False,
        past_kv: Optional[List[KVCache]] = None,
        use_cache: bool = False,
    ):
        """
        Args:
            input_ids: (B, T) token ids.
            targets:   (B, T) next-token ids, already aligned so that
                       targets[:, t] follows input_ids[:, t]. -100 = ignore.
            past_kv / use_cache: KV cache for incremental decoding.
        Returns:
            (logits, loss), or (logits, loss, present_kv) when use_cache=True.
        """
        B, T = input_ids.shape
        past_len = 0 if not past_kv else past_kv[0][0].size(2)
        if past_len + T > self.config.max_seq_len:
            raise ValueError(f"Sequence length {past_len + T} exceeds maximum {self.config.max_seq_len}")

        x = self.token_emb(input_ids)
        if self.pos_emb is not None:
            x = x + self.pos_emb(torch.arange(past_len, past_len + T, device=input_ids.device))
        x = self.dropout(x)

        presents: List[KVCache] = []
        for i, block in enumerate(self.blocks):
            x, present = block(x, store_attention=store_attention,
                               past_kv=past_kv[i] if past_kv else None, use_cache=use_cache)
            if use_cache:
                presents.append(present)
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
            )
        if use_cache:
            return logits, loss, presents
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
        use_cache: bool = True,
    ) -> torch.Tensor:
        """
        Autoregressive sampling.

        temperature <= 0 means greedy decoding. top_k <= 0 and top_p >= 1
        disable those filters. repetition_penalty > 1 discourages repeating
        tokens already in the context (CTRL-style). With use_cache, keys and
        values are reused between steps; when the context window fills up,
        the cache is rebuilt from the most recent max_seq_len - 1 tokens.
        """
        was_training = self.training
        self.eval()
        max_len = self.config.max_seq_len
        finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)
        cache: Optional[List[KVCache]] = None

        for _ in range(max_new_tokens):
            if use_cache:
                if cache is None or cache[0][0].size(2) + 1 > max_len:
                    context = input_ids[:, -(max_len - 1):] if cache is not None else input_ids[:, -max_len:]
                    logits, _, cache = self(context, use_cache=True)
                else:
                    logits, _, cache = self(input_ids[:, -1:], past_kv=cache, use_cache=True)
            else:
                logits, _ = self(input_ids[:, -max_len:])
            logits = logits[:, -1, :].float()

            if repetition_penalty != 1.0:
                context_ids = input_ids[:, -max_len:]
                prev = torch.gather(logits, 1, context_ids)
                prev = torch.where(prev > 0, prev / repetition_penalty, prev * repetition_penalty)
                logits.scatter_(1, context_ids, prev)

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
    """
    Build a config from saved values, with the architecture read off the
    weights themselves (so checkpoints that predate a config field load
    with the settings they were actually trained with).
    """
    arch = dict(saved)
    vocab, dim = sd["token_emb.weight"].shape
    arch["vocab_size"], arch["embed_dim"] = int(vocab), int(dim)
    arch["num_layers"] = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})

    if "pos_emb.weight" in sd:
        arch["pos_encoding"] = "learned"
        arch["max_seq_len"] = int(sd["pos_emb.weight"].shape[0])
    else:
        arch["pos_encoding"] = "rope"
    arch["norm"] = "layernorm" if "ln_f.bias" in sd else "rmsnorm"
    if "blocks.0.ffn.w1.weight" in sd:
        arch["ffn_type"] = "swiglu"
        arch["ffn_dim"] = int(sd["blocks.0.ffn.w1.weight"].shape[0])
    else:
        arch["ffn_type"] = "gelu"
        arch["ffn_dim"] = int(sd["blocks.0.ffn.0.weight"].shape[0])
    if "tie_weights" not in saved:
        arch["tie_weights"] = "lm_head.weight" not in sd or torch.equal(
            sd["lm_head.weight"], sd["token_emb.weight"])

    cfg = FinanceGPTConfig.from_dict(arch)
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
    if config.tie_weights:
        sd.setdefault("lm_head.weight", sd["token_emb.weight"])
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, ckpt


def save_checkpoint(path: Union[str, Path], model: FinanceGPT, **extra: Any) -> None:
    """Save weights + config as plain data (loadable with weights_only=True)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": model.config.to_dict(), **extra}, path)


if __name__ == "__main__":
    for name, config in (("modern", FinanceGPTConfig()), ("legacy", FinanceGPTConfig.legacy())):
        print(f"FinanceGPT ({name}): {FinanceGPT(config).num_parameters():,} parameters")
    config = FinanceGPTConfig()
    model = FinanceGPT(config)
    x = torch.randint(0, config.vocab_size, (2, 64))
    logits, loss = model(x, targets=x)
    print(f"logits {tuple(logits.shape)}, loss {loss.item():.3f} (≈ ln(vocab) = {torch.log(torch.tensor(8000.)):.3f})")
    out = model.generate(torch.tensor([[2, 100, 200]]), max_new_tokens=10)
    print(f"generated ids: {out[0].tolist()}")
