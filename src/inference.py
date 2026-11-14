"""Shared helpers for loading a trained FinanceGPT and generating text."""

from pathlib import Path
from typing import Optional, Tuple, Union

import torch

from src.model.transformer import FinanceGPT, load_checkpoint
from src.tokenizer.bpe import BPETokenizer

DEFAULT_CHECKPOINT = "checkpoints/best.pt"
DEFAULT_TOKENIZER = "checkpoints/tokenizer.json"


def load(
    checkpoint: Union[str, Path] = DEFAULT_CHECKPOINT,
    tokenizer_path: Union[str, Path] = DEFAULT_TOKENIZER,
    device: str = "cpu",
) -> Tuple[FinanceGPT, BPETokenizer]:
    """Load a model + tokenizer pair, with a clear error if files are missing."""
    for p, what in ((checkpoint, "checkpoint"), (tokenizer_path, "tokenizer")):
        if not Path(p).exists():
            raise FileNotFoundError(
                f"{what} not found at '{p}'. Train a model first "
                f"(python src/training/train.py) or pass the right path.")
    tokenizer = BPETokenizer.from_file(str(tokenizer_path))
    model, _ = load_checkpoint(checkpoint, device=device)
    if model.config.vocab_size < len(tokenizer):
        raise ValueError(f"Tokenizer has {len(tokenizer)} tokens but the model only "
                         f"{model.config.vocab_size}; they were not trained together.")
    return model, tokenizer


def generate_text(
    model: FinanceGPT,
    tokenizer: BPETokenizer,
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 0.7,
    top_k: int = 20,
    top_p: float = 1.0,
    repetition_penalty: float = 1.1,
    include_prompt: bool = True,
    seed: Optional[int] = None,
) -> str:
    """Generate a continuation of `prompt`."""
    if seed is not None:
        torch.manual_seed(seed)
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt, add_bos=True)
    # Leave room for the new tokens inside the context window
    budget = model.config.max_seq_len - max_new_tokens
    if budget > 0 and len(prompt_ids) > budget:
        prompt_ids = [tokenizer.bos_id] + prompt_ids[-(budget - 1):]
    ids = torch.tensor([prompt_ids], device=device)
    out = model.generate(ids, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k,
                         top_p=top_p, eos_id=tokenizer.eos_id, repetition_penalty=repetition_penalty)
    new = out[0].tolist() if include_prompt else out[0, len(prompt_ids):].tolist()
    return tokenizer.decode(new)
