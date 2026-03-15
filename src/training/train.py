"""
FinanceGPT Training Loop

Optimized for CPU training:
- Gradient accumulation (simulate larger batches)
- Mixed precision where beneficial
- Gradient checkpointing (trade compute for memory)
- Learning rate scheduling
- Checkpointing and logging

Expected training time on modern CPU:
- ~10M params, ~500K tokens: 2-4 hours
"""

import os
import sys
import time
import json
import math
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.transformer import FinanceGPT, FinanceGPTConfig
from tokenizer.bpe import BPETokenizer
from data.dataset import FinanceDataConfig, create_dataloader


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    
    # Training duration
    num_epochs: int = 10
    max_steps: Optional[int] = None  # Override epochs if set
    
    # Batch size and accumulation
    batch_size: int = 8
    gradient_accumulation_steps: int = 4  # Effective batch = 8 * 4 = 32
    
    # Learning rate
    learning_rate: float = 3e-4
    min_lr: float = 1e-5
    warmup_steps: int = 100
    
    # Regularization
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0  # Gradient clipping
    
    # Checkpointing
    checkpoint_dir: str = "./checkpoints"
    save_every_n_steps: int = 500
    
    # Logging
    log_every_n_steps: int = 10
    eval_every_n_steps: int = 100


class Trainer:
    """
    Training manager for FinanceGPT.
    
    Handles:
    - Training loop
    - Gradient accumulation
    - Learning rate scheduling
    - Checkpointing
    - Logging
    """
    
    def __init__(
        self,
        model: FinanceGPT,
        tokenizer: BPETokenizer,
        train_config: TrainingConfig,
        data_config: FinanceDataConfig,
    ):
        self.model     = model
        self.tokenizer = tokenizer
        self.train_config = train_config
        self.data_config = data_config
        
        # Setup device (CPU for this project)
        self.device = torch.device("cpu")
        self.model.to(self.device)
        
        print(f"Training on: {self.device}")
        
        # Create checkpoint directory
        Path(train_config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        
        # Setup optimizer
        self.optimizer = self._create_optimizer()
        
        # Setup dataloaders
        self.train_loader = create_dataloader(tokenizer, data_config, split="train")
        self.val_loader   = create_dataloader(tokenizer, data_config, split="val")

        # Setup scheduler
        total_steps = len(self.train_loader) * train_config.num_epochs
        if train_config.max_steps:
            total_steps = min(total_steps, train_config.max_steps)
        
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=train_config.min_lr
        )
        
        # Training state
        self.global_step = 0
        self.best_loss = float('inf')
        self.training_log = []
    
    def _create_optimizer(self) -> AdamW:
        """Create AdamW optimizer with weight decay."""
        # Separate parameters for weight decay
        decay_params = []
        no_decay_params = []
        
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if 'bias' in name or 'ln' in name or 'embedding' in name:
                    no_decay_params.append(param)
                else:
                    decay_params.append(param)
        
        optimizer_groups = [
            {"params": decay_params, "weight_decay": self.train_config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        
        return AdamW(optimizer_groups, lr=self.train_config.learning_rate)
    
    def _get_lr(self) -> float:
        """Get current learning rate with warmup."""
        if self.global_step < self.train_config.warmup_steps:
            # Linear warmup
            return self.train_config.learning_rate * (self.global_step / self.train_config.warmup_steps)
        return self.scheduler.get_last_lr()[0]
    
    def train_step(self, batch) -> float:
        """Single training step."""
        input_ids, targets = batch
        input_ids = input_ids.to(self.device)
        targets = targets.to(self.device)
        
        # Forward pass
        logits = self.model(input_ids)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        # Scale loss for gradient accumulation
        loss = loss / self.train_config.gradient_accumulation_steps
        
        # Backward pass
        loss.backward()
        
        return loss.item() * self.train_config.gradient_accumulation_steps
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        num_batches = 0
        epoch_start = time.time()
        
        accumulated_loss = 0.0
        
        for batch_idx, batch in enumerate(self.train_loader):
            # Accumulate gradients
            loss = self.train_step(batch)
            accumulated_loss += loss
            
            # Update weights every gradient_accumulation_steps
            if (batch_idx + 1) % self.train_config.gradient_accumulation_steps == 0:
                # Clip gradients
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.train_config.max_grad_norm
                )
                
                # Apply warmup
                if self.global_step < self.train_config.warmup_steps:
                    lr = self._get_lr()
                    for param_group in self.optimizer.param_groups:
                        param_group['lr'] = lr
                
                # Optimizer step
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                
                self.global_step += 1
                total_loss += accumulated_loss
                num_batches += 1
                
                # Periodic sample generation
                if self.global_step % self.train_config.eval_every_n_steps == 0:
                    sample = generate_sample(self.model, self.tokenizer, "The company reported")
                    print(f"\n  [Sample @ step {self.global_step}] {sample}\n")
                    self.model.train()

                # Logging
                if self.global_step % self.train_config.log_every_n_steps == 0:
                    avg_loss = accumulated_loss
                    lr = self._get_lr()
                    perplexity = math.exp(min(avg_loss, 20))  # Cap to avoid overflow
                    
                    elapsed = time.time() - epoch_start
                    tokens_per_sec = (batch_idx + 1) * self.data_config.batch_size * self.data_config.seq_length / elapsed
                    
                    log_entry = {
                        "step": self.global_step,
                        "loss": avg_loss,
                        "perplexity": perplexity,
                        "lr": lr,
                        "tokens_per_sec": tokens_per_sec,
                    }
                    self.training_log.append(log_entry)
                    
                    print(f"  Step {self.global_step:5d} | "
                          f"Loss: {avg_loss:.4f} | "
                          f"PPL: {perplexity:.2f} | "
                          f"LR: {lr:.2e} | "
                          f"Tok/s: {tokens_per_sec:.0f}")
                
                # Checkpointing
                if self.global_step % self.train_config.save_every_n_steps == 0:
                    self.save_checkpoint(f"step_{self.global_step}")
                
                # Max steps check
                if self.train_config.max_steps and self.global_step >= self.train_config.max_steps:
                    break
                
                accumulated_loss = 0.0
        
        epoch_time = time.time() - epoch_start
        avg_epoch_loss = total_loss / max(num_batches, 1)
        
        return {
            "epoch": epoch,
            "loss": avg_epoch_loss,
            "perplexity": math.exp(min(avg_epoch_loss, 20)),
            "time": epoch_time,
        }
    
    def eval_epoch(self) -> Dict[str, float]:
        """Evaluate on validation set."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in self.val_loader:
                input_ids, targets = batch
                input_ids = input_ids.to(self.device)
                targets   = targets.to(self.device)
                logits = self.model(input_ids)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        return {
            "val_loss": avg_loss,
            "val_perplexity": math.exp(min(avg_loss, 20)),
        }

    def train(self):
        """Full training loop."""
        print("\n" + "=" * 60)
        print("TRAINING STARTED")
        print("=" * 60)
        print(f"\nConfig:")
        print(f"  Epochs: {self.train_config.num_epochs}")
        print(f"  Batch size: {self.train_config.batch_size}")
        print(f"  Gradient accumulation: {self.train_config.gradient_accumulation_steps}")
        print(f"  Effective batch size: {self.train_config.batch_size * self.train_config.gradient_accumulation_steps}")
        print(f"  Learning rate: {self.train_config.learning_rate}")
        print(f"  Steps per epoch: ~{len(self.train_loader) // self.train_config.gradient_accumulation_steps}")
        print()
        
        training_start = time.time()
        
        for epoch in range(self.train_config.num_epochs):
            print(f"\n{'='*60}")
            print(f"EPOCH {epoch + 1}/{self.train_config.num_epochs}")
            print(f"{'='*60}")
            
            epoch_stats = self.train_epoch(epoch)
            val_stats   = self.eval_epoch()

            print(f"\nEpoch {epoch + 1} complete:")
            print(f"  Train loss:  {epoch_stats['loss']:.4f}  PPL: {epoch_stats['perplexity']:.2f}")
            print(f"  Val   loss:  {val_stats['val_loss']:.4f}  PPL: {val_stats['val_perplexity']:.2f}")
            print(f"  Time: {epoch_stats['time']:.1f}s")

            # Save best model (based on val loss)
            if val_stats['val_loss'] < self.best_loss:
                self.best_loss = val_stats['val_loss']
                self.save_checkpoint("best")
                print(f"  New best model saved (val loss {self.best_loss:.4f})")
            
            # Max steps check
            if self.train_config.max_steps and self.global_step >= self.train_config.max_steps:
                print("\nMax steps reached. Stopping training.")
                break
        
        total_time = time.time() - training_start
        print(f"\n{'='*60}")
        print("TRAINING COMPLETE")
        print(f"{'='*60}")
        print(f"Total time: {total_time/60:.1f} minutes")
        print(f"Final loss: {epoch_stats['loss']:.4f}")
        print(f"Best loss: {self.best_loss:.4f}")
        
        # Save final model
        self.save_checkpoint("final")
        self.save_training_log()
    
    def save_checkpoint(self, name: str):
        """Save model checkpoint."""
        path = Path(self.train_config.checkpoint_dir) / f"{name}.pt"
        
        checkpoint = {
            "model": self.model.state_dict(),
            "config": self.model.config,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "best_loss": self.best_loss,
            "train_config": asdict(self.train_config),
        }
        
        torch.save(checkpoint, path)
        print(f"  Checkpoint saved: {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.global_step = checkpoint["global_step"]
        self.best_loss = checkpoint["best_loss"]
        
        print(f"Loaded checkpoint from {path}")
        print(f"  Resuming from step {self.global_step}")
    
    def save_training_log(self):
        """Save training log to JSON."""
        path = Path(self.train_config.checkpoint_dir) / "training_log.json"
        with open(path, 'w') as f:
            json.dump(self.training_log, f, indent=2)
        print(f"Training log saved: {path}")


def generate_sample(model: FinanceGPT, tokenizer: BPETokenizer, prompt: str):
    """Generate sample text from a prompt."""
    model.eval()
    
    # Encode prompt
    input_ids = tokenizer.encode(prompt)
    input_ids = [tokenizer.vocab.get("<BOS>", 2)] + input_ids
    input_tensor = torch.tensor([input_ids], dtype=torch.long)
    
    # Generate
    with torch.no_grad():
        output_ids = model.generate(
            input_tensor,
            max_new_tokens=50,
            temperature=0.8,
            top_k=40,
        )
    
    # Decode
    generated_text = tokenizer.decode(output_ids[0].tolist())
    return generated_text


def main():
    """Main training script."""
    print("=" * 60)
    print("FINANCEGPT TRAINING")
    print("=" * 60)
    
    # Create configs
    model_config = FinanceGPTConfig(
        vocab_size=8000,
        embed_dim=256,
        num_heads=8,
        num_layers=6,
        max_seq_len=512,
        ffn_dim=1024,
        dropout=0.1,
    )
    
    train_config = TrainingConfig(
        num_epochs=5,          # Reduced for faster demo
        batch_size=8,
        gradient_accumulation_steps=4,
        learning_rate=3e-4,
        warmup_steps=50,
        log_every_n_steps=5,
        save_every_n_steps=100,
        checkpoint_dir="./checkpoints",
    )
    
    data_config = FinanceDataConfig(
        seq_length=256,        # Shorter sequences for CPU
        batch_size=8,
        use_sec_filings=True,
        use_phrasebank=True,
        use_synthetic=True,
    )
    
    # Create model
    print("\n" + "=" * 60)
    print("INITIALIZING MODEL")
    print("=" * 60)
    model = FinanceGPT(model_config)
    
    # Create tokenizer (or load if exists)
    print("\n" + "=" * 60)
    print("PREPARING TOKENIZER")
    print("=" * 60)
    
    tokenizer_path = "./checkpoints/tokenizer.json"
    if os.path.exists(tokenizer_path):
        tokenizer = BPETokenizer()
        tokenizer.load(tokenizer_path)
    else:
        # Train tokenizer on sample data
        from data.dataset import SECEdgarDownloader, SyntheticFinanceGenerator
        
        sec = SECEdgarDownloader("./data/raw")
        gen = SyntheticFinanceGenerator()
        
        training_texts = sec.get_sample_filings() + gen.generate_batch(1000)
        
        tokenizer = BPETokenizer(vocab_size=model_config.vocab_size)
        tokenizer.train(training_texts)
        tokenizer.save(tokenizer_path)
    
    # Create trainer
    trainer = Trainer(model, tokenizer, train_config, data_config)

    # Resume from checkpoint if one exists
    resume_path = Path(train_config.checkpoint_dir) / "best.pt"
    if resume_path.exists():
        print(f"\nResuming from {resume_path}")
        trainer.load_checkpoint(str(resume_path))

    # Train!
    trainer.train()
    
    # Generate samples
    print("\n" + "=" * 60)
    print("GENERATION SAMPLES")
    print("=" * 60)
    
    prompts = [
        "The company reported",
        "Revenue increased",
        "Analysts expect",
    ]
    
    for prompt in prompts:
        print(f"\nPrompt: '{prompt}'")
        generated = generate_sample(model, tokenizer, prompt)
        print(f"Generated: {generated}")


if __name__ == "__main__":
    main()
