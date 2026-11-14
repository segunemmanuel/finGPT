"""Tests for: model upgrades + KV cache, number normalization, SEC/PhraseBank data, filing Q&A."""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import (FinanceDataConfig, FinancialPhraseBank, SECEdgarDownloader,
                              SyntheticFinanceGenerator, collect_texts, dedup_paragraphs)
from src.model.transformer import FinanceGPT, FinanceGPTConfig, load_checkpoint, save_checkpoint
from src.rag import BM25, FilingIndex, answer, build_qa_prompt, terms
from src.tokenizer.bpe import BPETokenizer, normalize_numbers
from src.training.finetune import make_context_qa_examples

TINY = dict(vocab_size=300, embed_dim=32, num_heads=4, num_layers=2, max_seq_len=48, ffn_dim=64, dropout=0.0)
ARCHS = {
    "modern": {},
    "legacy": dict(pos_encoding="learned", norm="layernorm", ffn_type="gelu", tie_weights=False),
    "mixed": dict(pos_encoding="rope", norm="layernorm", ffn_type="gelu", tie_weights=False),
}


# ── Model upgrades ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("arch", ARCHS)
def test_kv_cache_matches_full_recompute(arch):
    torch.manual_seed(0)
    model = FinanceGPT(FinanceGPTConfig(**TINY, **ARCHS[arch])).eval()
    prompt = torch.randint(8, 300, (2, 5))
    # 60 new tokens > max_seq_len 48, so the cache has to roll over
    fast = model.generate(prompt, max_new_tokens=60, temperature=0, eos_id=None, use_cache=True)
    slow = model.generate(prompt, max_new_tokens=60, temperature=0, eos_id=None, use_cache=False)
    assert fast.shape == (2, 65)
    assert torch.equal(fast[:, :48], slow[:, :48])  # identical before the window fills


@pytest.mark.parametrize("arch", ARCHS)
def test_incremental_logits_equal_full_forward(arch):
    torch.manual_seed(1)
    model = FinanceGPT(FinanceGPTConfig(**TINY, **ARCHS[arch])).eval()
    x = torch.randint(0, 300, (1, 12))
    full, _ = model(x)
    logits, _, cache = model(x[:, :7], use_cache=True)
    step_logits = [logits]
    for t in range(7, 12):
        lg, _, cache = model(x[:, t:t + 1], past_kv=cache, use_cache=True)
        step_logits.append(lg)
    assert torch.allclose(torch.cat(step_logits, dim=1), full, atol=1e-5)
    # 3-token chunk on top of a cache exercises the explicit offset mask
    _, _, c = model(x[:, :4], use_cache=True)
    chunk, _, _ = model(x[:, 4:7], past_kv=c, use_cache=True)
    assert torch.allclose(chunk, full[:, 4:7], atol=1e-5)


def test_rope_is_relative():
    """With RoPE, q·k depends only on the distance between positions."""
    from src.model.attention import RotaryEmbedding
    rope = RotaryEmbedding(head_dim=16, max_seq_len=64)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)
    dot = lambda i, j: (rope(q, start_pos=i) * rope(k, start_pos=j)).sum()
    assert torch.allclose(dot(3, 1), dot(40, 38), atol=1e-4)


def test_tied_weights_and_param_savings():
    tied = FinanceGPT(FinanceGPTConfig(**TINY))
    untied = FinanceGPT(FinanceGPTConfig(**TINY, tie_weights=False))
    assert tied.lm_head.weight is tied.token_emb.weight
    assert untied.num_parameters() - tied.num_parameters() == 300 * 32


@pytest.mark.parametrize("arch", ARCHS)
def test_architecture_detected_from_checkpoint(arch, tmp_path):
    torch.manual_seed(2)
    model = FinanceGPT(FinanceGPTConfig(**TINY, **ARCHS[arch])).eval()
    # Old-style config: only the basic fields, so the architecture must be read off the weights
    old_cfg = {"num_heads": 4, "max_seq_len": 48, "vocab_size": 300, "embed_dim": 32}
    torch.save({"model": model.state_dict(), "config": old_cfg}, tmp_path / "m.pt")
    loaded, _ = load_checkpoint(tmp_path / "m.pt")
    for k in ("pos_encoding", "norm", "ffn_type", "tie_weights", "ffn_dim"):
        assert getattr(loaded.config, k) == getattr(model.config, k), k
    x = torch.randint(0, 300, (1, 10))
    assert torch.allclose(loaded(x)[0], model(x)[0], atol=1e-6)
    if loaded.config.tie_weights:
        assert loaded.lm_head.weight is loaded.token_emb.weight
    save_checkpoint(tmp_path / "n.pt", loaded)
    assert load_checkpoint(tmp_path / "n.pt")[0].config == loaded.config


def test_invalid_arch_rejected():
    with pytest.raises(ValueError):
        FinanceGPTConfig(norm="batchnorm")


# ── Number normalization ─────────────────────────────────────────────────────

@pytest.mark.parametrize("text,expected", [
    ("Revenue was $89.5 billion, up 8% in fiscal 2023.", "Revenue was <USD>, up <PCT> in fiscal 2023."),
    ("EPS of $2.47 vs. 1,250 employees; margin 43.2 percent.", "EPS of <USD> vs. <NUM> employees; margin <PCT>."),
    ("10-K item 7, US$ 5bn buyback, 3.5x leverage, Q3.", "10-K item <NUM>, <USD> buyback, 3.5x leverage, Q3."),
])
def test_normalize_numbers(text, expected):
    assert normalize_numbers(text) == expected


def test_number_tokens_are_atomic(tmp_path):
    corpus = SyntheticFinanceGenerator(seed=0).generate_batch(200)
    tok = BPETokenizer(vocab_size=300, normalize_numbers=True)
    tok.train(corpus, verbose=False)
    ids = tok.encode("Sales rose 12% to $4.1 billion from 3 stores.")
    assert tok.vocab["<PCT>"] in ids and tok.vocab["<USD>"] in ids and tok.vocab["<NUM>"] in ids
    assert tok.decode(ids) == "sales rose <PCT> to <USD> from <NUM> stores."
    assert not any(ch.isdigit() for t in tok.vocab if t not in tok.special_tokens for ch in t)
    tok.save(str(tmp_path / "t.json"))
    again = BPETokenizer.from_file(str(tmp_path / "t.json"))
    assert again.normalize_numbers and again.encode("up 5%") == tok.encode("up 5%")


def test_old_tokenizer_files_keep_raw_digits(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"vocab": {"<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3, "1": 8, "%": 9},
                                "merges": []}))
    tok = BPETokenizer.from_file(str(path))
    assert not tok.normalize_numbers and tok.encode("1%") == [8, 9]


# ── Data sources (offline fixtures in the real API formats) ──────────────────

@pytest.fixture
def sec_cache(tmp_path):
    """Cached EDGAR responses: ticker map, submissions JSON and two filings."""
    sec = tmp_path / "raw" / "sec"
    sec.mkdir(parents=True)
    (sec / "company_tickers.json").write_text(json.dumps(
        {"0": {"cik_str": 999, "ticker": "TEST", "title": "Test Corp"}}))
    (sec / "submissions_999.json").write_text(json.dumps({"filings": {"recent": {
        "form": ["8-K", "10-K", "10-Q", "10-K"],
        "accessionNumber": ["0000-1", "0000999-24-000001", "0000999-24-000002", "0000999-23-000001"],
        "primaryDocument": ["x.htm", "test-20231231.htm", "q.htm", "test-20221231.htm"],
        "filingDate": ["2024-03-01", "2024-02-01", "2024-05-01", "2023-02-01"],
    }}}))
    boiler = ("<p>Our business is subject to extensive regulation, and changes in laws could "
              "adversely affect our results of operations and financial condition.</p>")
    for acc, sales in (("000099924000001", "rose 12%"), ("000099923000001", "fell 3%")):
        (sec / f"999_{acc}.txt").write_text(
            "<html><body><div><span>Item 7. Management's Discussion and Analysis</span></div>"
            f"<p>Net sales {sales} to $9.1 billion, driven by strong demand for cloud services "
            "and higher average selling prices across all geographic segments.</p>" + boiler +
            "<p>Item 1A. Risk Factors</p><p>Competition in the cloud market is intense and pricing "
            "pressure could reduce our margins significantly over the coming fiscal years.</p>" + boiler +
            "</body></html>")
    return tmp_path / "raw"


def test_sec_offline_from_cache(sec_cache):
    sec = SECEdgarDownloader(str(sec_cache), offline=True)
    assert sec.cik_for("test") == 999 and sec.cik_for("AAPL") == 320193 and sec.cik_for("NOPE") is None
    filings = sec.list_filings(999, "10-K", 5)
    assert [f["primary_document"] for f in filings] == ["test-20231231.htm", "test-20221231.htm"]
    texts = sec.get_all_filings(["TEST", "NOPE"], forms=("10-K",), per_form=2)
    joined = "\n".join(texts)
    assert "Net sales rose 12%" in joined and "Net sales fell 3%" in joined
    deduped, removed = dedup_paragraphs(texts)
    assert removed >= 2  # boilerplate repeated across the two years and sections
    assert "\n".join(deduped).count("subject to extensive regulation") == 1


def test_phrasebank_parse_and_split(tmp_path):
    pb_dir = tmp_path / "phrasebank"
    pb_dir.mkdir()
    lines = [f"Sentence number {i} about operating profit .@{['positive', 'negative', 'neutral'][i % 3]}"
             for i in range(400)]
    (pb_dir / "Sentences_AllAgree.txt").write_bytes("\n".join(lines).encode("latin-1"))
    pb = FinancialPhraseBank(str(tmp_path), offline=True)
    train, test = pb.split()
    assert len(train) + len(test) == 400 and 40 < len(test) < 130
    assert not {d["text"] for d in train} & {d["text"] for d in test}
    assert pb.split() == (train, test)  # deterministic

    builtin = FinancialPhraseBank(str(tmp_path / "empty"), offline=True)
    assert len(builtin.get_samples()) == 22 and builtin.is_builtin


def test_collect_texts_uses_new_sources(sec_cache):
    cfg = FinanceDataConfig(raw_dir=str(sec_cache), offline=True, use_gutenberg=False,
                            sec_tickers=["TEST"], sec_forms=("10-K",), num_synthetic=5)
    texts = collect_texts(cfg, verbose=False)
    assert any("cloud services" in t for t in texts)
    assert sum("Sentiment:" in t for t in texts) == 22


# ── Filing Q&A ───────────────────────────────────────────────────────────────

FILING = """Item 1. Business
We design and sell smartphones, wearables and cloud services to consumers and enterprises worldwide.
Item 1A. Risk Factors
Our operations depend on a small number of outsourcing partners located in Asia. Supply chain
disruptions, tariffs and geopolitical tensions could materially affect our ability to ship products.
Item 7. Management's Discussion and Analysis
Net sales increased 8% to $383 billion. Services revenue grew 16% driven by advertising and cloud
subscriptions, while hardware sales declined slightly due to weaker demand in China.
"""


def test_bm25_ranks_relevant_doc():
    bm = BM25([terms("dividend paid to shareholders"), terms("supply chain disruption in asia"),
               terms("the weather")])
    assert bm.top(terms("risks to the supply chain"), 1)[0][0] == 1


def test_filing_qa_extractive_and_generated():
    index = FilingIndex.from_text(FILING, "TEST 10-K", words=30, overlap=5)
    assert {p.section.split(".")[0] for p in index.passages} == {"Item 1", "Item 1A", "Item 7"}

    res = answer(index, "What are the supply chain risks?", k=2)
    assert "outsourcing partners" in res["extractive"] or "Supply chain" in res["extractive"]
    assert res["sources"][0]["section"].startswith("Item 1A") and res["generated"] is None

    res = answer(index, "How much did services revenue grow?")
    assert "Services revenue grew 16%" in res["extractive"]

    tok = BPETokenizer(vocab_size=400)
    tok.train([FILING] + SyntheticFinanceGenerator(seed=0).generate_batch(100), verbose=False)
    model = FinanceGPT(FinanceGPTConfig(**{**TINY, "vocab_size": len(tok), "max_seq_len": 128}))
    res = answer(index, "How much did services revenue grow?", model, tok, max_new_tokens=10)
    assert isinstance(res["generated"], str)
    assert answer(index, "zebra xylophone")["extractive"].startswith("No relevant")


def test_filing_index_from_ticker_offline(sec_cache):
    index = FilingIndex.from_ticker("TEST", "10-K", str(sec_cache), offline=True)
    assert index.title == "TEST 10-K filed 2024-02-01"
    assert "rose 12%" in answer(index, "How did net sales change?")["extractive"]
    with pytest.raises(LookupError):
        FilingIndex.from_ticker("TEST", "10-Q", str(sec_cache), offline=True)


def test_context_qa_examples_answer_is_in_context():
    for instruction, response in make_context_qa_examples(20, seed=3):
        context = instruction.split("Context: ")[1].split("\nQuestion:")[0]
        assert response in context
    assert build_qa_prompt("ctx", "q?").endswith("### Response:")


def test_app_ask_endpoint(sec_cache, monkeypatch):
    sys.argv = ["app.py"]
    import app
    monkeypatch.setattr(app, "_model", None)
    monkeypatch.setattr(app, "_tokenizer", None)
    monkeypatch.setitem(app._settings, "data_dir", str(sec_cache))
    monkeypatch.setitem(app._settings, "offline", True)
    app._indexes.clear()
    c = app.app.test_client()
    r = c.post("/ask", json={"ticker": "test", "form": "10-K", "question": "How did net sales change?"})
    assert r.status_code == 200 and "rose 12%" in r.json["extractive"]
    assert c.post("/ask", json={"ticker": "TEST", "form": "10-Q", "question": "x?"}).status_code == 404
    assert c.post("/ask", json={"ticker": "!!", "question": "x?"}).status_code == 400
    assert b"Ask a filing" in c.get("/").data
