import math
import random
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import FinanceDataConfig, FinanceDataset, SyntheticFinanceGenerator, create_dataloaders
from src.model.attention import CausalSelfAttention
from src.model.transformer import (FinanceGPT, FinanceGPTConfig, convert_legacy_state_dict,
                                   load_checkpoint, save_checkpoint)
from src.tokenizer.bpe import BPETokenizer
from src.training.evaluate import eval_sentiment, compute_perplexity
from src.training.finetune import IGNORE, InstructionDataset
from src.training.train import warmup_cosine

TINY = dict(vocab_size=300, embed_dim=32, num_heads=4, num_layers=2, max_seq_len=64, ffn_dim=64, dropout=0.0)
LEGACY = dict(pos_encoding="learned", norm="layernorm", ffn_type="gelu", tie_weights=False)


@pytest.fixture(scope="module")
def corpus():
    return SyntheticFinanceGenerator(seed=0).generate_batch(300)


@pytest.fixture(scope="module")
def tokenizer(corpus):
    tok = BPETokenizer(vocab_size=300)
    tok.train(corpus, verbose=False)
    return tok


# ── Tokenizer ────────────────────────────────────────────────────────────────

def _legacy_encode(tok, text):
    """The original encode: apply every merge in training order."""
    out = []
    for word in tok.pattern.findall(text.lower()):
        parts = list(word)
        for merge in tok.merges:
            i = 0
            while i < len(parts) - 1:
                if (parts[i], parts[i + 1]) == merge:
                    parts = parts[:i] + [parts[i] + parts[i + 1]] + parts[i + 2:]
                else:
                    i += 1
        out.extend(tok.vocab.get(p, tok.vocab["<UNK>"]) for p in parts)
    return out


def test_rank_encoding_matches_legacy(tokenizer, corpus):
    samples = corpus[:50] + ["EBITDA rose 12.5% to $3.1bn; guidance unchanged!", "zzz qqq xylophone"]
    for text in samples:
        assert tokenizer.encode(text) == _legacy_encode(tokenizer, text)


def test_roundtrip_and_save_load(tokenizer, corpus, tmp_path):
    text = corpus[3]
    assert tokenizer.decode(tokenizer.encode(text)) == text.lower()
    path = tmp_path / "tok.json"
    tokenizer.save(str(path))
    other = BPETokenizer.from_file(str(path))
    assert other.encode(text) == tokenizer.encode(text)
    assert len(other) == len(tokenizer) <= 300


def test_special_ids(tokenizer):
    ids = tokenizer.encode("revenue", add_bos=True, add_eos=True)
    assert ids[0] == 2 and ids[-1] == 3
    assert tokenizer.decode(ids) == "revenue"


# ── Model ────────────────────────────────────────────────────────────────────

def test_attention_is_causal_and_paths_agree():
    torch.manual_seed(0)
    attn = CausalSelfAttention(embed_dim=32, num_heads=4, dropout=0.0, max_seq_len=16).eval()
    x = torch.randn(2, 10, 32)
    explicit, _ = attn(x, store_attention=True)
    w = attn.attention_weights
    assert torch.all(w.triu(diagonal=1) == 0)
    assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)))
    assert torch.allclose(attn(x)[0], explicit, atol=1e-5)
    # Changing a future token must not change earlier outputs
    x2 = x.clone()
    x2[:, -1] += 1.0
    assert torch.allclose(attn(x2)[0][:, :-1], explicit[:, :-1], atol=1e-5)


def test_forward_loss_and_generate():
    torch.manual_seed(0)
    model = FinanceGPT(FinanceGPTConfig(**TINY))
    x = torch.randint(0, 300, (2, 20))
    logits, loss = model(x[:, :-1], targets=x[:, 1:])
    assert logits.shape == (2, 19, 300)
    assert abs(loss.item() - math.log(300)) < 0.5  # ~uniform at init
    y = x[:, 1:].clone()
    y[:, :5] = -100
    _, masked = model(x[:, :-1], targets=y)
    assert torch.isfinite(masked)

    out = model.generate(torch.tensor([[2, 10, 11]]), max_new_tokens=8, temperature=0)
    again = model.generate(torch.tensor([[2, 10, 11]]), max_new_tokens=8, temperature=0)
    assert out.shape[1] <= 11 and torch.equal(out, again)  # greedy is deterministic
    batch = model.generate(torch.tensor([[2, 10], [2, 11]]), max_new_tokens=5, top_p=0.9)
    assert batch.shape[0] == 2


def test_model_can_overfit_a_batch():
    torch.manual_seed(0)
    model = FinanceGPT(FinanceGPTConfig(**TINY))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, 300, (4, 17))
    for _ in range(150):
        _, loss = model(x[:, :-1], targets=x[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5


# ── Checkpoint compatibility ─────────────────────────────────────────────────

class _ColabAttention(nn.Module):
    """Verbatim structure of the model that produced checkpoints/best.pt."""

    def __init__(self, c):
        super().__init__()
        self.num_heads, self.head_dim = c.num_heads, c.embed_dim // c.num_heads
        self.scale = math.sqrt(self.head_dim)
        self.qkv = nn.Linear(c.embed_dim, 3 * c.embed_dim)
        self.out_proj = nn.Linear(c.embed_dim, c.embed_dim)
        self.dropout = nn.Dropout(c.dropout)
        m = torch.triu(torch.ones(c.max_seq_len, c.max_seq_len), diagonal=1)
        self.register_buffer("mask", m.masked_fill(m == 1, float("-inf")))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        a = F.softmax((q @ k.transpose(-2, -1)) / self.scale + self.mask[:T, :T], dim=-1)
        return self.out_proj((a @ v).transpose(1, 2).reshape(B, T, C))


class _ColabBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln1, self.attn, self.ln2 = nn.LayerNorm(c.embed_dim), _ColabAttention(c), nn.LayerNorm(c.embed_dim)
        self.ffn = nn.Sequential(nn.Linear(c.embed_dim, c.ffn_dim), nn.GELU(),
                                 nn.Linear(c.ffn_dim, c.embed_dim), nn.Dropout(c.dropout))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class _ColabGPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.token_emb = nn.Embedding(c.vocab_size, c.embed_dim)
        self.pos_emb = nn.Embedding(c.max_seq_len, c.embed_dim)
        self.dropout = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList([_ColabBlock(c) for _ in range(c.num_layers)])
        self.ln_f = nn.LayerNorm(c.embed_dim)
        self.lm_head = nn.Linear(c.embed_dim, c.vocab_size, bias=False)

    def forward(self, ids):
        x = self.token_emb(ids) + self.pos_emb(torch.arange(ids.size(1)))
        for b in self.blocks:
            x = b(x)
        return self.lm_head(self.ln_f(x))


def test_loads_colab_checkpoint_with_pickled_main_config(tmp_path, monkeypatch):
    # Simulate a notebook: config class defined in __main__, pickled into the file
    main_mod = sys.modules["__main__"]
    FinanceGPTConfigNB = type("FinanceGPTConfig", (), {"__module__": "__main__"})
    monkeypatch.setattr(main_mod, "FinanceGPTConfig", FinanceGPTConfigNB, raising=False)
    cfg = FinanceGPTConfigNB()
    cfg.__dict__.update(TINY | {"num_heads": 2})

    torch.manual_seed(0)
    ref = _ColabGPT(types.SimpleNamespace(**cfg.__dict__)).eval()
    path = tmp_path / "best.pt"
    torch.save({"model": ref.state_dict(), "config": cfg}, path)
    monkeypatch.delattr(main_mod, "FinanceGPTConfig")  # not importable at load time

    model, _ = load_checkpoint(path)
    assert model.config.num_heads == 2 and model.config.embed_dim == 32
    x = torch.randint(0, 300, (1, 12))
    assert torch.allclose(model(x)[0], ref(x), atol=1e-5)


def test_legacy_src_state_dict_converts():
    torch.manual_seed(0)
    model = FinanceGPT(FinanceGPTConfig(**TINY, **LEGACY)).eval()
    legacy = {}
    for k, v in model.state_dict().items():
        k2 = (k.replace("token_emb.", "token_embedding.").replace("pos_emb.", "position_embedding.")
               .replace("ln_f.", "ln_final.").replace(".attn.out_proj.", ".attention.out_proj.")
               .replace(".ffn.", ".ffn.net."))
        if ".attn.qkv." in k:
            for name, part in zip("qkv", v.chunk(3, dim=0)):
                legacy[k.replace("attn.qkv", f"attention.{name}_proj")] = part
        else:
            legacy[k2] = v
    converted = convert_legacy_state_dict(legacy)
    assert converted.keys() == model.state_dict().keys()
    for k, v in model.state_dict().items():
        assert torch.equal(converted[k], v)


def test_save_load_roundtrip_is_weights_only(tmp_path):
    model = FinanceGPT(FinanceGPTConfig(**TINY, **LEGACY))
    save_checkpoint(tmp_path / "m.pt", model, global_step=3)
    torch.load(tmp_path / "m.pt", weights_only=True)  # plain data only
    loaded, ckpt = load_checkpoint(tmp_path / "m.pt")
    assert ckpt["global_step"] == 3 and loaded.config == model.config


# ── Data / training pieces ───────────────────────────────────────────────────

def test_dataset_targets_are_shifted():
    ds = FinanceDataset(torch.arange(21), seq_length=5)
    assert len(ds) == 4
    x, y = ds[1]
    assert x.tolist() == [5, 6, 7, 8, 9] and y.tolist() == [6, 7, 8, 9, 10]


def test_dataloaders_offline(tokenizer, tmp_path):
    cfg = FinanceDataConfig(processed_dir=str(tmp_path / "p"), raw_dir=str(tmp_path / "raw"),
                            seq_length=32, batch_size=4, use_sec_filings=False,
                            use_gutenberg=False, offline=True, num_synthetic=200)
    train, val = create_dataloaders(tokenizer, cfg)
    x, y = next(iter(train))
    assert x.shape == (4, 32) and torch.equal(x[:, 1:], y[:, :-1])
    assert len(val) > 0
    assert list((tmp_path / "p").glob("tokens_*.pt"))  # cached, keyed by tokenizer


def test_warmup_cosine_schedule():
    lrs = [warmup_cosine(s, 10, 100, 1e-3, 1e-5) for s in range(100)]
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)
    assert lrs[-1] == pytest.approx(1e-5 / 1e-3, rel=0.05)
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:]))


def test_instruction_dataset_masks_prompt(tokenizer):
    ds = InstructionDataset([("What is EBITDA?", "Earnings before interest.")], tokenizer, seq_length=48)
    x, y = ds[0]
    prompt_len = len(tokenizer.encode("### Instruction: What is EBITDA?\n### Response:", add_bos=True))
    assert (y[: prompt_len - 1] == IGNORE).all()
    assert (y[prompt_len - 1:] != IGNORE).any()
    assert y[-1] == IGNORE  # padding ignored


def test_eval_metrics_run(tokenizer):
    model = FinanceGPT(FinanceGPTConfig(**(TINY | {"vocab_size": len(tokenizer)})))
    assert compute_perplexity(model, tokenizer, ["revenue increased 10%"]) > 1
    res = eval_sentiment(model, tokenizer)
    assert 0 <= res["accuracy"] <= 1 and len(res["details"]) == res["total"]


def test_train_main_end_to_end(tmp_path):
    from src.training import train
    random.seed(0)
    train.main(["--preset", "small", "--offline", "--no-sec", "--no-gutenberg", "--vocab-size", "400",
                "--seq-length", "32", "--batch-size", "4", "--grad-accum", "2", "--max-steps", "6",
                "--epochs", "1", "--eval-every", "3", "--log-every", "2",
                "--checkpoint-dir", str(tmp_path / "ckpt"), "--data-dir", str(tmp_path / "data")])
    for name in ("best.pt", "last.pt", "final.pt", "tokenizer.json", "training_log.json"):
        assert (tmp_path / "ckpt" / name).exists(), name
    model, _ = load_checkpoint(tmp_path / "ckpt" / "best.pt")
    assert model.config.embed_dim == 128

    # Resume continues from the saved step instead of starting over
    train.main(["--preset", "small", "--offline", "--no-sec", "--no-gutenberg", "--seq-length", "32",
                "--batch-size", "4", "--grad-accum", "2", "--max-steps", "8", "--epochs", "2",
                "--eval-every", "0", "--resume",
                "--checkpoint-dir", str(tmp_path / "ckpt"), "--data-dir", str(tmp_path / "data")])
    assert torch.load(tmp_path / "ckpt" / "last.pt", weights_only=True)["global_step"] == 8
