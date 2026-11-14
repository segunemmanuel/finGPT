"""
FinanceGPT instruction fine-tuning.

Template:
    ### Instruction: {instruction}
    ### Response: {response}<EOS>

Loss is computed on the response tokens only (the prompt is context, not a
target), and padding is ignored.

    python src/training/finetune.py
    python src/training/finetune.py --base checkpoints/best.pt --epochs 30
"""

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.inference import DEFAULT_TOKENIZER, generate_text, load  # noqa: E402
from src.model.transformer import FinanceGPT, save_checkpoint  # noqa: E402
from src.tokenizer.bpe import BPETokenizer  # noqa: E402
from src.training.train import pick_device, warmup_cosine  # noqa: E402

IGNORE = -100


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

def make_context_qa_examples(n: int = 80, seed: int = 0) -> List[Tuple[str, str]]:
    """
    Synthetic reading-comprehension pairs in the filing-Q&A format: a short
    context of earnings sentences, a question about one of them, and that
    sentence as the answer. Teaches the model to copy from the context
    rather than invent, which is what src/rag.py relies on.
    """
    import random
    from src.data.dataset import SyntheticFinanceGenerator
    from src.rag import QA_INSTRUCTION

    rng = random.Random(seed)
    g = SyntheticFinanceGenerator(seed=seed)
    out = []
    for _ in range(n):
        companies = rng.sample(g.companies, 3)
        facts = []
        for co in companies:
            m, d = rng.choice(g.metrics), rng.choice(g.directions)
            pct, per = rng.choice(g.percentages), rng.choice(g.time_periods)
            facts.append((co, m, f"{co}'s {m} {d} {pct} {per}."))
        co, m, sentence = rng.choice(facts)
        question = rng.choice([f"How did {co}'s {m} change?", f"What happened to {m} at {co}?",
                               f"Did {co}'s {m} go up or down?"])
        context = " ".join(f[2] for f in facts)
        out.append((f"{QA_INSTRUCTION}\nContext: {context}\nQuestion: {question}", sentence))
    return out


PROMPT_TEMPLATE = "### Instruction: {instruction}\n### Response:"


def format_prompt(instruction: str) -> str:
    return PROMPT_TEMPLATE.format(instruction=instruction)


class InstructionDataset(Dataset):
    """(input_ids, targets) pairs; prompt and padding positions are IGNORE in targets."""

    def __init__(self, data: List[Tuple[str, str]], tokenizer: BPETokenizer, seq_length: int = 256):
        self.seq_length = seq_length
        self.pad_id = tokenizer.pad_id
        self.examples: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for instruction, response in data:
            prompt_ids = tokenizer.encode(format_prompt(instruction), add_bos=True)
            response_ids = tokenizer.encode(" " + response, add_eos=True)
            ids = (prompt_ids + response_ids)[: seq_length + 1]
            labels = ([IGNORE] * len(prompt_ids) + response_ids)[: seq_length + 1]
            x = torch.tensor(ids[:-1], dtype=torch.long)
            y = torch.tensor(labels[1:], dtype=torch.long)
            self.examples.append((x, y))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx):
        x, y = self.examples[idx]
        pad = self.seq_length - len(x)
        if pad > 0:
            x = F.pad(x, (0, pad), value=self.pad_id)
            y = F.pad(y, (0, pad), value=IGNORE)
        return x, y


@dataclass
class FinetuneConfig:
    num_epochs: int = 20
    batch_size: int = 4
    learning_rate: float = 1e-4
    min_lr: float = 1e-6
    warmup_steps: int = 20
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    seq_length: int = 256
    freeze_embeddings: bool = True
    num_context_qa: int = 80          # synthetic filing-Q&A examples (0 to disable)
    checkpoint_dir: str = "./checkpoints"
    log_every_n_steps: int = 5
    device: str = "auto"


class Finetuner:
    def __init__(self, model: FinanceGPT, tokenizer: BPETokenizer, config: FinetuneConfig,
                 data: Optional[List[Tuple[str, str]]] = None):
        if data is None:
            data = INSTRUCTION_DATA + make_context_qa_examples(config.num_context_qa)
        self.model, self.tokenizer, self.config = model, tokenizer, config
        self.device = pick_device(config.device)
        self.model.to(self.device)

        seq_len = min(config.seq_length, model.config.max_seq_len)
        dataset = InstructionDataset(data, tokenizer, seq_len)
        self.loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
        print(f"  Fine-tune dataset: {len(dataset)} examples")

        if config.freeze_embeddings:
            for name, p in self.model.named_parameters():
                p.requires_grad = "emb" not in name
        trainable = [p for p in model.parameters() if p.requires_grad]
        print(f"  Trainable parameters: {sum(p.numel() for p in trainable):,}")

        self.optimizer = AdamW(trainable, lr=config.learning_rate, weight_decay=config.weight_decay)
        total = max(1, len(self.loader) * config.num_epochs)
        self.scheduler = LambdaLR(self.optimizer, lambda s: warmup_cosine(
            s, config.warmup_steps, total, config.learning_rate, config.min_lr))
        self.global_step = 0
        self.best_loss = float("inf")

    def train(self) -> None:
        print("\n" + "=" * 50 + "\nINSTRUCTION FINE-TUNING\n" + "=" * 50)
        ckpt_dir = Path(self.config.checkpoint_dir)
        for epoch in range(self.config.num_epochs):
            self.model.train()
            total, steps = 0.0, 0
            for x, y in self.loader:
                x, y = x.to(self.device), y.to(self.device)
                _, loss = self.model(x, targets=y)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                total += loss.item()
                steps += 1
                self.global_step += 1
                if self.global_step % self.config.log_every_n_steps == 0:
                    print(f"  Step {self.global_step:4d} | Loss {loss.item():.4f} | "
                          f"PPL {math.exp(min(loss.item(), 20)):.1f}")

            avg = total / max(steps, 1)
            print(f"Epoch {epoch + 1}/{self.config.num_epochs} - avg loss {avg:.4f}")
            if avg < self.best_loss:
                self.best_loss = avg
                save_checkpoint(ckpt_dir / "finetuned_best.pt", self.model,
                                global_step=self.global_step, train_loss=avg)

        save_checkpoint(ckpt_dir / "finetuned_final.pt", self.model, global_step=self.global_step)
        print(f"\nFine-tuning complete. Best train loss: {self.best_loss:.4f}")
        print(f"Saved: {ckpt_dir / 'finetuned_best.pt'}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Instruction fine-tune FinanceGPT")
    p.add_argument("--base", default="checkpoints/best.pt")
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--train-embeddings", action="store_true")
    p.add_argument("--context-qa", type=int, default=80, help="synthetic filing-Q&A examples")
    p.add_argument("--checkpoint-dir", default="./checkpoints")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    model, tokenizer = load(args.base, args.tokenizer)
    print(f"Loaded pre-trained model: {model.num_parameters():,} params")

    cfg = FinetuneConfig(num_epochs=args.epochs, learning_rate=args.lr, batch_size=args.batch_size,
                         freeze_embeddings=not args.train_embeddings, num_context_qa=args.context_qa,
                         checkpoint_dir=args.checkpoint_dir, device=args.device)
    Finetuner(model, tokenizer, cfg).train()

    print("\n--- Sample outputs after fine-tuning ---")
    for instruction in ["What is EBITDA?", "Analyze sentiment: Revenue declined 10%"]:
        prompt = format_prompt(instruction)
        out = generate_text(model, tokenizer, prompt, max_new_tokens=60, temperature=0.3,
                            top_k=10, include_prompt=False, seed=0)
        print(f"\n{prompt}\n{out.strip()}")


if __name__ == "__main__":
    main()
