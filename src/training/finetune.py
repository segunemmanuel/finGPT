"""
FinanceGPT Instruction Fine-Tuning

Trains the model on (instruction, response) pairs using a
prompt template, so it learns to answer finance questions.

Template:
    ### Instruction: {instruction}
    ### Response: {response}

Run after pre-training:
    python src/training/finetune.py
"""

import os
import sys
import time
import json
import math
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, str(Path(__file__).parent.parent))

from model.transformer import FinanceGPT, FinanceGPTConfig
from tokenizer.bpe import BPETokenizer


# ── Instruction dataset ──────────────────────────────────────────────────────

INSTRUCTION_DATA: List[Tuple[str, str]] = [
    # Financial concepts
    ("What is EBITDA?",
     "EBITDA stands for Earnings Before Interest, Taxes, Depreciation, and Amortization. "
     "It measures a company's core operating profitability before non-cash charges and financing costs."),
    ("How is P/E ratio calculated?",
     "P/E ratio is calculated by dividing the current stock price by earnings per share (EPS). "
     "A high P/E suggests investors expect strong future growth; a low P/E may indicate undervaluation."),
    ("What is market capitalization?",
     "Market capitalization is the total market value of a company's outstanding shares, "
     "calculated as share price multiplied by total shares outstanding."),
    ("What is a dividend yield?",
     "Dividend yield is the annual dividend per share divided by the stock price, expressed as a percentage. "
     "It shows how much a company pays in dividends relative to its share price."),
    ("What is operating margin?",
     "Operating margin is operating income divided by revenue. "
     "It shows what percentage of revenue remains after paying operating expenses, before interest and taxes."),
    ("What is free cash flow?",
     "Free cash flow is operating cash flow minus capital expenditures. "
     "It represents cash a company generates after maintaining and expanding its asset base."),
    ("What is return on equity?",
     "Return on equity (ROE) is net income divided by shareholders' equity. "
     "It measures how efficiently management uses equity capital to generate profits."),
    ("What is the debt-to-equity ratio?",
     "The debt-to-equity ratio is total liabilities divided by shareholders' equity. "
     "It indicates the relative proportion of debt and equity used to finance assets."),
    ("What is EPS?",
     "Earnings per share (EPS) is net income divided by the weighted average number of shares outstanding. "
     "It is a key metric for assessing a company's profitability on a per-share basis."),
    ("What is working capital?",
     "Working capital is current assets minus current liabilities. "
     "It measures a company's short-term liquidity and ability to meet near-term obligations."),
    # Sentiment analysis
    ("Analyze sentiment: Revenue exceeded analyst expectations by 15%",
     "Positive. The company outperformed forecasts, which typically signals strong demand and effective management execution."),
    ("Analyze sentiment: The company announced 5,000 layoffs",
     "Negative. Layoffs indicate cost pressures or declining business conditions, which may hurt morale and future growth."),
    ("Analyze sentiment: Operating margins improved significantly",
     "Positive. Margin expansion suggests improved efficiency, pricing power, or cost discipline."),
    ("Analyze sentiment: Management lowered guidance for the fiscal year",
     "Negative. Reduced guidance signals weaker-than-expected business conditions ahead."),
    ("Analyze sentiment: Cash flow generation remained robust",
     "Positive. Strong cash flow indicates financial health and the ability to fund operations, dividends, and growth."),
    ("Analyze sentiment: Credit rating was downgraded to junk status",
     "Negative. A junk rating increases borrowing costs and may restrict access to capital markets."),
    # Analysis tasks
    ("What are the key risks in a 10-K filing?",
     "Key risks in a 10-K typically include: market and competitive risks, regulatory and legal risks, "
     "macroeconomic risks such as interest rates and inflation, operational risks, cybersecurity risks, "
     "and risks specific to the company's industry and business model."),
    ("How do you evaluate if a stock is overvalued?",
     "To evaluate overvaluation, compare the stock's P/E, P/S, and EV/EBITDA ratios to peers and historical averages. "
     "A discounted cash flow (DCF) analysis can estimate intrinsic value. If the market price significantly exceeds "
     "intrinsic value with no justifying growth catalysts, the stock may be overvalued."),
    ("What does it mean when a company beats earnings estimates?",
     "Beating earnings estimates means the company reported higher EPS or revenue than analysts predicted. "
     "This typically causes a positive stock reaction as it signals stronger-than-expected business performance."),
    ("Summarize what management discussion and analysis covers",
     "Management Discussion and Analysis (MD&A) covers: an overview of business performance, "
     "analysis of revenue and expense trends, discussion of liquidity and capital resources, "
     "critical accounting policies, and forward-looking statements about expected future performance."),
]

PROMPT_TEMPLATE = "### Instruction: {instruction}\n### Response: {response}"


class InstructionDataset(Dataset):
    def __init__(self, data: List[Tuple[str, str]], tokenizer: BPETokenizer, seq_length: int = 256):
        self.seq_length = seq_length
        eos = tokenizer.vocab.get("<EOS>", 3)
        bos = tokenizer.vocab.get("<BOS>", 2)

        self.examples: List[torch.Tensor] = []
        for instruction, response in data:
            text = PROMPT_TEMPLATE.format(instruction=instruction, response=response)
            ids = [bos] + tokenizer.encode(text) + [eos]
            if len(ids) < 4:
                continue
            # Pad or truncate to seq_length + 1
            if len(ids) > seq_length + 1:
                ids = ids[:seq_length + 1]
            self.examples.append(torch.tensor(ids, dtype=torch.long))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        seq = self.examples[idx]
        # Pad to seq_length + 1 if shorter
        pad = self.seq_length + 1 - len(seq)
        if pad > 0:
            seq = F.pad(seq, (0, pad), value=0)
        return seq[:-1], seq[1:]


# ── Fine-tuning config ────────────────────────────────────────────────────────

@dataclass
class FinetuneConfig:
    num_epochs: int = 20
    batch_size: int = 4
    learning_rate: float = 1e-4        # Lower LR than pre-training
    min_lr: float = 1e-6
    warmup_steps: int = 20
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    seq_length: int = 256
    checkpoint_dir: str = "./checkpoints"
    log_every_n_steps: int = 5


# ── Trainer ───────────────────────────────────────────────────────────────────

class Finetuner:
    def __init__(self, model: FinanceGPT, tokenizer: BPETokenizer, config: FinetuneConfig):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = torch.device("cpu")
        self.model.to(self.device)

        dataset = InstructionDataset(INSTRUCTION_DATA, tokenizer, config.seq_length)
        self.loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=0)
        print(f"  Fine-tune dataset: {len(dataset)} examples")

        # Only fine-tune transformer blocks + lm_head; freeze embeddings
        for name, p in self.model.named_parameters():
            p.requires_grad = "emb" not in name

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Trainable parameters: {trainable:,}")

        self.optimizer = AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=config.learning_rate, weight_decay=config.weight_decay
        )
        total_steps = len(self.loader) * config.num_epochs
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=total_steps, eta_min=config.min_lr)
        self.global_step = 0
        self.best_loss = float('inf')

    def train(self):
        print("\n" + "=" * 50)
        print("INSTRUCTION FINE-TUNING")
        print("=" * 50)

        for epoch in range(self.config.num_epochs):
            self.model.train()
            total_loss = 0.0
            steps = 0

            for batch in self.loader:
                input_ids, targets = batch
                input_ids = input_ids.to(self.device)
                targets   = targets.to(self.device)

                # Warmup
                if self.global_step < self.config.warmup_steps:
                    lr = self.config.learning_rate * (self.global_step + 1) / self.config.warmup_steps
                    for g in self.optimizer.param_groups:
                        g['lr'] = lr

                logits = self.model(input_ids)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1),
                                       ignore_index=0)  # ignore padding
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()

                total_loss += loss.item()
                steps += 1
                self.global_step += 1

                if self.global_step % self.config.log_every_n_steps == 0:
                    ppl = math.exp(min(loss.item(), 20))
                    print(f"  Step {self.global_step:4d} | Loss: {loss.item():.4f} | PPL: {ppl:.1f}")

            avg_loss = total_loss / max(steps, 1)
            print(f"\nEpoch {epoch+1}/{self.config.num_epochs} — avg loss: {avg_loss:.4f}")

            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                self._save("finetuned_best")

        self._save("finetuned_final")
        print(f"\nFine-tuning complete. Best loss: {self.best_loss:.4f}")
        print("Saved: checkpoints/finetuned_best.pt")

    def _save(self, name: str):
        path = Path(self.config.checkpoint_dir) / f"{name}.pt"
        torch.save({
            "model": self.model.state_dict(),
            "config": self.model.config,
            "global_step": self.global_step,
            "best_loss": self.best_loss,
        }, path)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 50)
    print("FINANCEGPT FINE-TUNING")
    print("=" * 50)

    tokenizer_path = "./checkpoints/tokenizer.json"
    base_checkpoint = "./checkpoints/best.pt"

    if not Path(base_checkpoint).exists():
        print(f"ERROR: {base_checkpoint} not found. Run train.py first.")
        return

    # Load tokenizer
    tokenizer = BPETokenizer()
    tokenizer.load(tokenizer_path)

    # Load pre-trained model
    FinanceGPTConfig_compat = type('FinanceGPTConfig', (), {})
    checkpoint = torch.load(base_checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint.get('config', FinanceGPTConfig())
    model = FinanceGPT(config)
    model.load_state_dict(checkpoint['model'])
    print(f"Loaded pre-trained model: {sum(p.numel() for p in model.parameters()):,} params")

    ft_config = FinetuneConfig()
    finetuner = Finetuner(model, tokenizer, ft_config)
    finetuner.train()

    # Quick test
    print("\n--- Sample outputs after fine-tuning ---")
    model.eval()
    for prompt in ["### Instruction: What is EBITDA?\n### Response:",
                   "### Instruction: Analyze sentiment: Revenue declined 10%\n### Response:"]:
        ids = [tokenizer.vocab.get("<BOS>", 2)] + tokenizer.encode(prompt)
        tensor = torch.tensor([ids])
        out = model.generate(tensor, max_new_tokens=60, temperature=0.3, top_k=10)
        print(f"\nPrompt: {prompt}")
        print(f"Output: {tokenizer.decode(out[0].tolist())}")


if __name__ == "__main__":
    main()
