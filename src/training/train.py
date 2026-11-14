"""
FinanceGPT pre-training.

Features:
- Gradient accumulation (effective batch = batch_size * grad_accum)
- Linear warmup + cosine decay, scheduled per optimizer step
- AdamW with weight decay on matrices only (not biases / LayerNorm / embeddings)
- Gradient clipping, periodic validation, best/last checkpoints
- True resume (model, optimizer, scheduler, step, epoch)
- Auto device selection (CUDA > Apple MPS > CPU), bf16 autocast on CUDA

Examples:
    python src/training/train.py                       # default ~13.7M model
    python src/training/train.py --preset small        # quick CPU experiment
    python src/training/train.py --resume              # continue from last.pt
    python src/training/train.py --offline --max-steps 200
"""

import argparse
import json
import math
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.dataset import FinanceDataConfig, collect_texts, create_dataloaders  # noqa: E402
from src.model.transformer import FinanceGPT, FinanceGPTConfig, save_checkpoint  # noqa: E402
from src.tokenizer.bpe import BPETokenizer  # noqa: E402

PRESETS = {
    "small":   dict(embed_dim=128, num_heads=4, num_layers=4),
    "default": dict(embed_dim=384, num_heads=6, num_layers=6),
    "large":   dict(embed_dim=512, num_heads=8, num_layers=8),
}


def ffn_hidden(embed_dim: int, ffn_type: str) -> int:
    """4x expansion for GELU; 2/3 of that (rounded to 32) for SwiGLU, which keeps params equal."""
    if ffn_type == "gelu":
        return 4 * embed_dim
    return int(round(8 * embed_dim / 3 / 32)) * 32


@dataclass
class TrainingConfig:
    num_epochs: int = 5
    max_steps: Optional[int] = None          # optimizer steps; overrides epochs if reached first
    gradient_accumulation_steps: int = 4
    learning_rate: float = 3e-4
    min_lr: float = 1e-5
    warmup_steps: int = 50
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    checkpoint_dir: str = "./checkpoints"
    save_every_n_steps: int = 500
    log_every_n_steps: int = 10
    eval_every_n_steps: int = 200
    sample_every_n_steps: int = 200
    sample_prompt: str = "The company reported"
    device: str = "auto"
    seed: int = 1337


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def warmup_cosine(step: int, warmup: int, total: int, base_lr: float, min_lr: float) -> float:
    """LR multiplier: linear warmup to 1, then cosine decay to min_lr/base_lr."""
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    floor = min_lr / base_lr
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


class Trainer:
    def __init__(self, model: FinanceGPT, tokenizer: BPETokenizer,
                 train_config: TrainingConfig, data_config: FinanceDataConfig):
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = train_config
        self.data_config = data_config

        self.device = pick_device(train_config.device)
        self.model.to(self.device)
        print(f"Training on: {self.device}")

        self.amp = (torch.autocast("cuda", dtype=torch.bfloat16)
                    if self.device.type == "cuda" and torch.cuda.is_bf16_supported() else nullcontext())

        self.ckpt_dir = Path(train_config.checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.train_loader, self.val_loader = create_dataloaders(tokenizer, data_config)

        self.steps_per_epoch = max(1, len(self.train_loader) // train_config.gradient_accumulation_steps)
        self.total_steps = self.steps_per_epoch * train_config.num_epochs
        if train_config.max_steps:
            self.total_steps = min(self.total_steps, train_config.max_steps)

        self.optimizer = self._create_optimizer()
        self.scheduler = LambdaLR(self.optimizer, lambda s: warmup_cosine(
            s, train_config.warmup_steps, self.total_steps, train_config.learning_rate, train_config.min_lr))

        self.global_step = 0
        self.start_epoch = 0
        self.best_val_loss = float("inf")
        self.training_log = []
        self._last_eval: Dict[str, float] = {}
        self._last_eval_step = -1

    def _create_optimizer(self) -> AdamW:
        decay, no_decay = [], []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 and "emb" not in name else no_decay).append(p)
        groups = [{"params": decay, "weight_decay": self.cfg.weight_decay},
                  {"params": no_decay, "weight_decay": 0.0}]
        kwargs = {"fused": True} if self.device.type == "cuda" else {}
        return AdamW(groups, lr=self.cfg.learning_rate, betas=(0.9, 0.95), **kwargs)

    # ------------------------------------------------------------------ loops
    def _optimizer_step(self) -> float:
        grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1
        return float(grad_norm)

    def _done(self) -> bool:
        return bool(self.cfg.max_steps) and self.global_step >= self.cfg.max_steps

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        accum = self.cfg.gradient_accumulation_steps
        t0 = time.time()
        window_loss, window_micro, epoch_loss, epoch_micro, tokens_seen = 0.0, 0, 0.0, 0, 0
        pending = 0

        for batch_idx, (x, y) in enumerate(self.train_loader):
            x, y = x.to(self.device), y.to(self.device)
            with self.amp:
                _, loss = self.model(x, targets=y)
            (loss / accum).backward()
            pending += 1

            window_loss += loss.item()
            window_micro += 1
            epoch_loss += loss.item()
            epoch_micro += 1
            tokens_seen += x.numel()

            last_batch = batch_idx + 1 == len(self.train_loader)
            if pending < accum and not last_batch:
                continue
            if pending < accum:  # rescale a partial accumulation at epoch end
                for p in self.model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(accum / pending)
            pending = 0
            grad_norm = self._optimizer_step()
            step = self.global_step

            if step % self.cfg.log_every_n_steps == 0:
                avg = window_loss / window_micro
                lr = self.scheduler.get_last_lr()[0]
                tps = tokens_seen / max(time.time() - t0, 1e-9)
                self.training_log.append({"step": step, "epoch": epoch, "loss": avg,
                                          "perplexity": math.exp(min(avg, 20)), "lr": lr,
                                          "grad_norm": grad_norm, "tokens_per_sec": tps})
                print(f"  Step {step:5d}/{self.total_steps} | Loss {avg:.4f} | "
                      f"PPL {math.exp(min(avg, 20)):8.2f} | LR {lr:.2e} | "
                      f"|g| {grad_norm:.2f} | {tps:,.0f} tok/s")
                window_loss, window_micro = 0.0, 0

            if self.cfg.eval_every_n_steps and step % self.cfg.eval_every_n_steps == 0:
                self._maybe_save_best(self.evaluate())
                self.model.train()

            if self.cfg.sample_every_n_steps and step % self.cfg.sample_every_n_steps == 0:
                print(f"\n  [Sample @ step {step}] {generate_sample(self.model, self.tokenizer, self.cfg.sample_prompt)}\n")
                self.model.train()

            if self.cfg.save_every_n_steps and step % self.cfg.save_every_n_steps == 0:
                self.save_training_state("last", epoch)

            if self._done():
                break

        avg = epoch_loss / max(epoch_micro, 1)
        return {"epoch": epoch, "loss": avg, "perplexity": math.exp(min(avg, 20)), "time": time.time() - t0}

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        if self._last_eval_step == self.global_step:
            return self._last_eval
        self.model.eval()
        total, n = 0.0, 0
        for x, y in self.val_loader:
            x, y = x.to(self.device), y.to(self.device)
            with self.amp:
                _, loss = self.model(x, targets=y)
            total += loss.item() * x.size(0)
            n += x.size(0)
        if n == 0:
            return {"val_loss": float("nan"), "val_perplexity": float("nan")}
        avg = total / n
        print(f"  [Eval @ step {self.global_step}] val loss {avg:.4f} | val PPL {math.exp(min(avg, 20)):.2f}")
        self._last_eval = {"val_loss": avg, "val_perplexity": math.exp(min(avg, 20))}
        self._last_eval_step = self.global_step
        return self._last_eval

    def _maybe_save_best(self, stats: Dict[str, float]) -> None:
        v = stats["val_loss"]
        if not math.isnan(v) and v < self.best_val_loss:
            self.best_val_loss = v
            save_checkpoint(self.ckpt_dir / "best.pt", self.model,
                            global_step=self.global_step, val_loss=v)
            print(f"  New best model saved (val loss {v:.4f})")

    def train(self) -> None:
        print("\n" + "=" * 60 + "\nTRAINING\n" + "=" * 60)
        print(f"  Parameters:      {self.model.num_parameters():,}")
        print(f"  Epochs:          {self.cfg.num_epochs} (starting at {self.start_epoch + 1})")
        print(f"  Effective batch: {self.data_config.batch_size} x {self.cfg.gradient_accumulation_steps}"
              f" = {self.data_config.batch_size * self.cfg.gradient_accumulation_steps} sequences")
        print(f"  Optimizer steps: {self.total_steps} ({self.steps_per_epoch}/epoch)")

        start = time.time()
        epoch_stats = None
        for epoch in range(self.start_epoch, self.cfg.num_epochs):
            if self._done():
                break
            print(f"\n{'=' * 60}\nEPOCH {epoch + 1}/{self.cfg.num_epochs}\n{'=' * 60}")
            epoch_stats = self.train_epoch(epoch)
            val = self.evaluate()
            print(f"\nEpoch {epoch + 1}: train loss {epoch_stats['loss']:.4f} | "
                  f"val loss {val['val_loss']:.4f} | {epoch_stats['time']:.1f}s")
            self._maybe_save_best(val)
            self.save_training_state("last", epoch + 1)

        print(f"\n{'=' * 60}\nTRAINING COMPLETE in {(time.time() - start) / 60:.1f} min")
        print(f"Best val loss: {self.best_val_loss:.4f}\n{'=' * 60}")
        save_checkpoint(self.ckpt_dir / "final.pt", self.model, global_step=self.global_step)
        self.save_training_log()

    # ------------------------------------------------------------ persistence
    def save_training_state(self, name: str, next_epoch: int) -> None:
        save_checkpoint(
            self.ckpt_dir / f"{name}.pt", self.model,
            optimizer=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict(),
            global_step=self.global_step,
            epoch=next_epoch,
            best_val_loss=self.best_val_loss,
            train_config=asdict(self.cfg),
        )

    def load_training_state(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        self.global_step = ckpt.get("global_step", 0)
        self.start_epoch = ckpt.get("epoch", 0)
        self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"Resumed from {path}: step {self.global_step}, epoch {self.start_epoch}")

    def save_training_log(self) -> None:
        path = self.ckpt_dir / "training_log.json"
        with open(path, "w") as f:
            json.dump(self.training_log, f, indent=2)
        print(f"Training log saved: {path}")


def generate_sample(model: FinanceGPT, tokenizer: BPETokenizer, prompt: str, max_new_tokens: int = 40) -> str:
    device = next(model.parameters()).device
    ids = torch.tensor([tokenizer.encode(prompt, add_bos=True)], device=device)
    out = model.generate(ids, max_new_tokens=max_new_tokens, temperature=0.8, top_k=40,
                         eos_id=tokenizer.eos_id)
    return tokenizer.decode(out[0].tolist())


def load_or_train_tokenizer(path: Path, vocab_size: int, data_config: FinanceDataConfig,
                            normalize_numbers: bool = True) -> BPETokenizer:
    if path.exists():
        return BPETokenizer.from_file(str(path))
    print("No tokenizer found - training one on the same corpus as the model...")
    tokenizer = BPETokenizer(vocab_size=vocab_size, normalize_numbers=normalize_numbers)
    tokenizer.train(collect_texts(data_config))
    tokenizer.save(str(path))
    return tokenizer


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pre-train FinanceGPT")
    p.add_argument("--preset", choices=PRESETS, default="default")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--seq-length", type=int, default=256)
    p.add_argument("--vocab-size", type=int, default=8000)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--checkpoint-dir", default="./checkpoints")
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", action="store_true", help="continue from <checkpoint-dir>/last.pt")
    p.add_argument("--offline", action="store_true", help="never hit the network; use cached data")
    p.add_argument("--no-sec", action="store_true")
    p.add_argument("--no-gutenberg", action="store_true")
    # Data
    p.add_argument("--tickers", default=None,
                   help="comma-separated tickers (default: ~50 large S&P 500 companies)")
    p.add_argument("--forms", default="10-K,10-Q", help="SEC form types, comma-separated")
    p.add_argument("--filings-per-form", type=int, default=4)
    p.add_argument("--no-dedup", action="store_true", help="keep repeated boilerplate paragraphs")
    p.add_argument("--phrasebank-agreement", default="AllAgree",
                   choices=["AllAgree", "75Agree", "66Agree", "50Agree"])
    p.add_argument("--no-normalize-numbers", action="store_true",
                   help="new tokenizers keep raw digits instead of <NUM>/<PCT>/<USD>")
    # Architecture
    p.add_argument("--pos-encoding", choices=["rope", "learned"], default="rope")
    p.add_argument("--norm", choices=["rmsnorm", "layernorm"], default="rmsnorm")
    p.add_argument("--ffn", choices=["swiglu", "gelu"], default="swiglu")
    p.add_argument("--no-tie", action="store_true", help="separate LM head and token embedding")
    p.add_argument("--legacy-arch", action="store_true",
                   help="original GPT-2 style: learned positions, LayerNorm, GELU, untied")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)

    ckpt_dir = Path(args.checkpoint_dir)
    data_config = FinanceDataConfig(
        data_dir=args.data_dir,
        raw_dir=str(Path(args.data_dir) / "raw"),
        processed_dir=str(Path(args.data_dir) / "processed"),
        seq_length=args.seq_length,
        batch_size=args.batch_size,
        use_sec_filings=not args.no_sec,
        use_gutenberg=not args.no_gutenberg,
        sec_tickers=[t.strip().upper() for t in args.tickers.split(",")] if args.tickers else None,
        sec_forms=tuple(f.strip().upper() for f in args.forms.split(",") if f.strip()),
        sec_filings_per_form=args.filings_per_form,
        dedup_paragraphs=not args.no_dedup,
        phrasebank_agreement=args.phrasebank_agreement,
        offline=args.offline,
        seed=args.seed,
    )
    train_config = TrainingConfig(
        num_epochs=args.epochs,
        max_steps=args.max_steps,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        checkpoint_dir=str(ckpt_dir),
        log_every_n_steps=args.log_every,
        eval_every_n_steps=args.eval_every,
        sample_every_n_steps=args.eval_every,
        device=args.device,
        seed=args.seed,
    )

    tokenizer = load_or_train_tokenizer(ckpt_dir / "tokenizer.json", args.vocab_size, data_config,
                                        normalize_numbers=not args.no_normalize_numbers)

    if args.legacy_arch:
        arch = dict(pos_encoding="learned", norm="layernorm", ffn_type="gelu", tie_weights=False)
    else:
        arch = dict(pos_encoding=args.pos_encoding, norm=args.norm, ffn_type=args.ffn,
                    tie_weights=not args.no_tie)
    preset = PRESETS[args.preset]
    model_config = FinanceGPTConfig(
        vocab_size=len(tokenizer),
        max_seq_len=max(512, args.seq_length),
        dropout=args.dropout,
        ffn_dim=ffn_hidden(preset["embed_dim"], arch["ffn_type"]),
        **preset,
        **arch,
    )
    model = FinanceGPT(model_config)
    print(f"FinanceGPT ({args.preset}): {model.num_parameters():,} parameters")

    trainer = Trainer(model, tokenizer, train_config, data_config)
    if args.resume:
        last = ckpt_dir / "last.pt"
        if last.exists():
            trainer.load_training_state(str(last))
        else:
            print(f"--resume given but {last} not found; starting fresh")
    trainer.train()

    print("\n" + "=" * 60 + "\nGENERATION SAMPLES\n" + "=" * 60)
    for prompt in ["The company reported", "Revenue increased", "Analysts expect"]:
        print(f"\n> {prompt}\n{generate_sample(model, tokenizer, prompt)}")


if __name__ == "__main__":
    main()
