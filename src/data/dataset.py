"""
Financial Data Pipeline

Sources (free and accessible):
1. SEC EDGAR - 10-K, 10-Q filings (real downloads via public API)
2. Project Gutenberg - public-domain finance/economics books
3. Financial PhraseBank - labeled sentiment data (sample)
4. Synthetic - template-generated augmentation

For CPU training, processed tokens are cached to disk to avoid
re-downloading and re-tokenizing on every run.
"""

import os
import re
import json
import time
import random
import requests
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
import torch
from torch.utils.data import Dataset, DataLoader


@dataclass
class FinanceDataConfig:
    """Data pipeline configuration."""
    data_dir: str = "./data"
    raw_dir: str = "./data/raw"
    processed_dir: str = "./data/processed"

    # Training params
    seq_length: int = 512
    batch_size: int = 8  # Small for CPU

    # Data sources
    use_sec_filings: bool = True
    use_gutenberg: bool = True
    use_phrasebank: bool = True
    use_synthetic: bool = True

    # Cache control
    force_refresh: bool = False  # Set True to re-download and re-tokenize


# ---------------------------------------------------------------------------
# Text Cleaning
# ---------------------------------------------------------------------------

class TextCleaner:
    """Shared text cleaning utilities for all data sources."""

    # Gutenberg header/footer markers
    _GB_START = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.IGNORECASE | re.DOTALL)
    _GB_END   = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG.*",          re.IGNORECASE | re.DOTALL)

    # HTML tags
    _HTML_TAG = re.compile(r"<[^>]+>")

    # SEC boilerplate patterns
    _PAGE_NUM  = re.compile(r"\n\s*\d+\s*\n")           # lone page numbers
    _TOC_LINE  = re.compile(r"\.{5,}.*?\d+\s*\n")       # "Section ......... 12"
    _XBRL_TAG  = re.compile(r"<[A-Za-z]+:[^>]*>.*?</[A-Za-z]+:[^>]*>", re.DOTALL)

    def clean_html(self, text: str) -> str:
        text = self._XBRL_TAG.sub(" ", text)
        text = self._HTML_TAG.sub(" ", text)
        # Decode common HTML entities
        text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
        text = text.replace("&nbsp;", " ").replace("&#160;", " ")
        return text

    def remove_boilerplate(self, text: str) -> str:
        text = self._PAGE_NUM.sub("\n", text)
        text = self._TOC_LINE.sub("", text)
        return text

    def normalize_whitespace(self, text: str) -> str:
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def strip_gutenberg_wrapper(self, text: str) -> str:
        """Remove Project Gutenberg legal headers and footers."""
        m = self._GB_START.search(text)
        if m:
            text = text[m.end():]
        m = self._GB_END.search(text)
        if m:
            text = text[:m.start()]
        return text

    def clean(self, text: str, is_html: bool = False) -> str:
        if is_html:
            text = self.clean_html(text)
        text = self.remove_boilerplate(text)
        text = self.normalize_whitespace(text)
        return text

    def split_paragraphs(self, text: str, min_len: int = 150) -> List[str]:
        """Split text into paragraphs, discarding very short ones."""
        paragraphs = re.split(r"\n\n+", text)
        return [p.strip() for p in paragraphs if len(p.strip()) >= min_len]

    def split_chunks(self, text: str, chunk_words: int = 400, min_len: int = 150) -> List[str]:
        """Split long text into ~chunk_words-word chunks."""
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_words):
            chunk = " ".join(words[i : i + chunk_words])
            if len(chunk) >= min_len:
                chunks.append(chunk)
        return chunks


_cleaner = TextCleaner()


# ---------------------------------------------------------------------------
# SEC EDGAR Downloader
# ---------------------------------------------------------------------------

class SECEdgarDownloader:
    """
    Download real SEC filings from EDGAR.

    10-K = Annual reports (comprehensive)
    10-Q = Quarterly reports

    Uses the public data.sec.gov JSON API — no API key required.
    SEC policy: max 10 requests/second, must include User-Agent header.
    """

    SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
    INDEX_URL       = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}-index.json"
    ARCHIVE_BASE    = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/{filename}"

    COMPANIES = {
        "AAPL": 320193,
        "MSFT": 789019,
        "JPM":  19617,
        "BAC":  70858,
        "WMT":  104169,
        "JNJ":  200406,
        "GOOGL":1652044,
        "AMZN": 1018724,
    }

    SECTION_HEADERS = [
        "management.{0,10}discussion",
        "results of operations",
        "risk factors",
        "liquidity and capital",
        "quantitative.*qualitative.*market risk",
        "critical accounting",
    ]

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir) / "sec"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.headers = {
            "User-Agent": "FinanceGPT Educational Project student@university.edu",
            "Accept-Encoding": "gzip, deflate",
        }
        self._section_re = re.compile(
            "|".join(self.SECTION_HEADERS), re.IGNORECASE
        )

    def _get(self, url: str, retries: int = 3) -> Optional[requests.Response]:
        for attempt in range(retries):
            try:
                time.sleep(0.12)  # Stay under 10 req/sec
                r = requests.get(url, headers=self.headers, timeout=20)
                if r.status_code == 200:
                    return r
                if r.status_code == 429:
                    time.sleep(2 ** attempt)
            except requests.RequestException:
                time.sleep(1)
        return None

    def _get_accession_numbers(self, cik: int, form_type: str = "10-K", max_filings: int = 3) -> List[str]:
        """Return list of accession numbers (dashes removed) for recent filings."""
        cache_path = self.data_dir / f"submissions_{cik}.json"
        if cache_path.exists():
            with open(cache_path) as f:
                data = json.load(f)
        else:
            r = self._get(self.SUBMISSIONS_URL.format(cik=cik))
            if not r:
                return []
            data = r.json()
            with open(cache_path, "w") as f:
                json.dump(data, f)

        filings = data.get("filings", {}).get("recent", {})
        forms  = filings.get("form", [])
        accs   = filings.get("accessionNumber", [])

        results = []
        for form, acc in zip(forms, accs):
            if form == form_type:
                results.append(acc.replace("-", ""))
            if len(results) >= max_filings:
                break
        return results

    def _get_primary_document(self, cik: int, acc_nodash: str) -> Optional[str]:
        """Return filename of the primary filing document."""
        r = self._get(self.INDEX_URL.format(cik=cik, acc_nodash=acc_nodash))
        if not r:
            return None
        try:
            data = r.json()
            for item in data.get("directory", {}).get("item", []):
                name = item.get("name", "")
                if name.endswith(".htm") or name.endswith(".txt"):
                    if not any(x in name.lower() for x in ["ex", "exhibit", "xsd", "cal", "def", "lab", "pre"]):
                        return name
        except Exception:
            pass
        return None

    def _extract_sections(self, text: str) -> List[str]:
        """Split filing text into meaningful sections."""
        lines = text.split("\n")
        sections: List[str] = []
        current: List[str] = []

        for line in lines:
            if self._section_re.search(line) and len(line.strip()) < 120:
                if current:
                    block = "\n".join(current).strip()
                    if len(block) >= 200:
                        sections.append(block)
                current = [line]
            else:
                current.append(line)

        if current:
            block = "\n".join(current).strip()
            if len(block) >= 200:
                sections.append(block)

        return sections

    def download_filing(self, ticker: str, cik: int) -> List[str]:
        """Download and extract text sections from recent 10-K filings."""
        texts: List[str] = []

        for acc_nodash in self._get_accession_numbers(cik, "10-K", max_filings=3):
            cache_path = self.data_dir / f"{cik}_{acc_nodash}.txt"

            if cache_path.exists():
                raw = cache_path.read_text(encoding="utf-8", errors="ignore")
            else:
                filename = self._get_primary_document(cik, acc_nodash)
                if not filename:
                    continue
                url = self.ARCHIVE_BASE.format(cik=cik, acc_nodash=acc_nodash, filename=filename)
                r = self._get(url)
                if not r:
                    continue
                raw = r.text
                cache_path.write_text(raw, encoding="utf-8", errors="ignore")

            is_html = "<html" in raw[:2000].lower() or "<HTML" in raw[:2000]
            cleaned = _cleaner.clean(raw, is_html=is_html)
            sections = self._extract_sections(cleaned)
            texts.extend(sections)

        return texts

    def get_all_filings(self) -> List[str]:
        """Download filings for all tracked companies."""
        all_texts: List[str] = []
        for ticker, cik in self.COMPANIES.items():
            print(f"  SEC: fetching {ticker} (CIK {cik})...", end=" ", flush=True)
            sections = self.download_filing(ticker, cik)
            print(f"{len(sections)} sections")
            all_texts.extend(sections)
        return all_texts

    # Keep backward-compat for any code still calling get_sample_filings()
    def get_sample_filings(self) -> List[str]:
        return self.get_all_filings()


# ---------------------------------------------------------------------------
# Project Gutenberg Downloader
# ---------------------------------------------------------------------------

class GutenbergDownloader:
    """
    Download public-domain finance/economics books from Project Gutenberg.

    Uses the Gutendex API (gutendex.com) to find books by topic, then
    downloads the plain-text versions and splits them into training chunks.
    """

    GUTENDEX_URL  = "https://gutendex.com/books/"
    GUTENBERG_TXT = "https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"

    TOPICS = ["economics", "finance", "commerce", "political economy"]

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir) / "gutenberg"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.headers = {"User-Agent": "FinanceGPT Educational Project"}

    def _get(self, url: str) -> Optional[requests.Response]:
        try:
            time.sleep(0.3)
            r = requests.get(url, headers=self.headers, timeout=30)
            return r if r.status_code == 200 else None
        except requests.RequestException:
            return None

    def _find_book_ids(self, max_books: int = 10) -> List[int]:
        """Query Gutendex for relevant book IDs."""
        seen: set = set()
        book_ids: List[int] = []

        for topic in self.TOPICS:
            r = self._get(f"{self.GUTENDEX_URL}?topic={topic}&languages=en")
            if not r:
                continue
            try:
                for book in r.json().get("results", []):
                    bid = book["id"]
                    if bid not in seen:
                        # Only take books with a plain-text format
                        fmts = book.get("formats", {})
                        if any("text/plain" in k for k in fmts):
                            seen.add(bid)
                            book_ids.append(bid)
                            if len(book_ids) >= max_books:
                                return book_ids
            except Exception:
                continue

        return book_ids

    def download_book(self, book_id: int) -> Optional[str]:
        """Download and return cleaned plain text of a Gutenberg book."""
        cache_path = self.data_dir / f"{book_id}.txt"

        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8", errors="ignore")

        r = self._get(self.GUTENBERG_TXT.format(book_id=book_id))
        if not r:
            return None

        raw = r.text
        cache_path.write_text(raw, encoding="utf-8", errors="ignore")
        return raw

    def get_all_texts(self, max_books: int = 8) -> List[str]:
        """Return list of training chunks from downloaded books."""
        all_chunks: List[str] = []
        book_ids = self._find_book_ids(max_books)

        for book_id in book_ids:
            print(f"  Gutenberg: book {book_id}...", end=" ", flush=True)
            raw = self.download_book(book_id)
            if not raw:
                print("failed")
                continue

            text = _cleaner.strip_gutenberg_wrapper(raw)
            text = _cleaner.clean(text, is_html=False)
            chunks = _cleaner.split_chunks(text, chunk_words=400)
            print(f"{len(chunks)} chunks")
            all_chunks.extend(chunks)

        return all_chunks


# ---------------------------------------------------------------------------
# Financial PhraseBank (kept as curated samples)
# ---------------------------------------------------------------------------

class FinancialPhraseBank:
    """
    Financial PhraseBank dataset - labeled financial sentiment.
    Source: https://www.researchgate.net/publication/251231107
    """

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir) / "phrasebank"
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def get_samples(self) -> List[Dict[str, str]]:
        return [
            {"text": "Revenue exceeded analyst expectations by 15%",           "sentiment": "positive"},
            {"text": "The company raised its full-year guidance",               "sentiment": "positive"},
            {"text": "Strong demand drove record quarterly earnings",           "sentiment": "positive"},
            {"text": "Operating margins improved significantly",                "sentiment": "positive"},
            {"text": "The acquisition is expected to be accretive to earnings", "sentiment": "positive"},
            {"text": "Cash flow generation remained robust",                   "sentiment": "positive"},
            {"text": "Market share gains accelerated in key segments",         "sentiment": "positive"},
            {"text": "The dividend was increased for the 25th consecutive year","sentiment": "positive"},
            {"text": "Revenue declined 8% due to weak consumer demand",        "sentiment": "negative"},
            {"text": "The company announced 5,000 layoffs",                    "sentiment": "negative"},
            {"text": "Profit margins compressed amid rising costs",            "sentiment": "negative"},
            {"text": "Management lowered guidance for the fiscal year",        "sentiment": "negative"},
            {"text": "The company faces a significant regulatory fine",        "sentiment": "negative"},
            {"text": "Credit rating was downgraded to junk status",            "sentiment": "negative"},
            {"text": "Key customers reduced orders significantly",             "sentiment": "negative"},
            {"text": "The CFO resigned amid accounting concerns",              "sentiment": "negative"},
            {"text": "Revenue was $45.2 billion for the quarter",              "sentiment": "neutral"},
            {"text": "The company operates in 50 countries",                   "sentiment": "neutral"},
            {"text": "The annual meeting will be held in May",                 "sentiment": "neutral"},
            {"text": "The CEO has served in the role for five years",          "sentiment": "neutral"},
            {"text": "The company was founded in 1985",                        "sentiment": "neutral"},
            {"text": "Headquarters are located in New York",                   "sentiment": "neutral"},
        ]


# ---------------------------------------------------------------------------
# Synthetic Generator
# ---------------------------------------------------------------------------

class SyntheticFinanceGenerator:
    """Generate synthetic financial text for training data augmentation."""

    def __init__(self):
        self.companies  = ["Apple", "Microsoft", "Google", "Amazon", "Tesla",
                           "JPMorgan", "Goldman Sachs", "Walmart", "Johnson & Johnson"]
        self.metrics    = ["revenue", "earnings", "profit", "sales", "income",
                           "cash flow", "margin", "EBITDA"]
        self.directions = ["increased", "decreased", "grew", "declined",
                           "improved", "fell", "rose", "dropped"]
        self.percentages   = ["5%", "8%", "10%", "12%", "15%", "20%", "25%"]
        self.time_periods  = ["year-over-year", "quarter-over-quarter",
                              "compared to last quarter", "from the prior year"]

    def generate_earnings_sentence(self) -> str:
        co  = random.choice(self.companies)
        m   = random.choice(self.metrics)
        d   = random.choice(self.directions)
        pct = random.choice(self.percentages)
        per = random.choice(self.time_periods)
        templates = [
            f"{co} reported that {m} {d} {pct} {per}.",
            f"The company's {m} {d} by {pct} {per}.",
            f"{m.capitalize()} at {co} {d} {pct}.",
            f"For the quarter, {co}'s {m} {d} {pct} {per}.",
        ]
        return random.choice(templates)

    def generate_qa_pair(self) -> Tuple[str, str]:
        qa_pairs = [
            ("What is EBITDA?",
             "EBITDA stands for Earnings Before Interest, Taxes, Depreciation, and Amortization. It measures a company's operating performance."),
            ("How is P/E ratio calculated?",
             "P/E ratio is calculated by dividing the stock price by earnings per share. It indicates how much investors pay per dollar of earnings."),
            ("What does market capitalization mean?",
             "Market capitalization is the total market value of a company's outstanding shares, calculated as share price times shares outstanding."),
            ("What is a dividend yield?",
             "Dividend yield is the annual dividend per share divided by the stock price, expressed as a percentage."),
            ("What is operating margin?",
             "Operating margin is operating income divided by revenue, showing what percentage of revenue remains after operating expenses."),
            ("What does it mean when a stock is overvalued?",
             "A stock is overvalued when its current price exceeds its estimated intrinsic value based on fundamentals like earnings and growth."),
        ]
        return random.choice(qa_pairs)

    def generate_batch(self, size: int = 100) -> List[str]:
        examples = []
        for _ in range(size):
            r = random.random()
            if r < 0.4:
                examples.append(self.generate_earnings_sentence())
            elif r < 0.7:
                q, a = self.generate_qa_pair()
                examples.append(f"Question: {q} Answer: {a}")
            else:
                sentences = [self.generate_earnings_sentence() for _ in range(3)]
                examples.append(" ".join(sentences))
        return examples


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class FinanceDataset(Dataset):
    """PyTorch Dataset for financial text sequences."""

    def __init__(
        self,
        tokens: torch.Tensor,
        seq_length: int = 512,
        start_frac: float = 0.0,
        end_frac: float = 1.0,
    ):
        self.seq_length = seq_length

        n_total = (len(tokens) - 1) // seq_length
        start_idx = int(n_total * start_frac)
        end_idx   = int(n_total * end_frac)

        # Slice the token tensor to only the relevant range
        self.tokens = tokens[start_idx * seq_length : end_idx * seq_length + 1]
        self.n_sequences = (len(self.tokens) - 1) // seq_length

    def __len__(self) -> int:
        return self.n_sequences

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_length
        chunk = self.tokens[start : start + self.seq_length + 1]
        return chunk[:-1], chunk[1:]


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def create_dataloader(
    tokenizer,
    config: FinanceDataConfig,
    split: str = "train",
) -> DataLoader:
    """
    Build a DataLoader for the given split.

    First run: downloads + cleans + tokenizes all sources, caches token tensor.
    Subsequent runs: loads from cache unless config.force_refresh is True.
    """
    processed_dir = Path(config.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    cache_file = processed_dir / "all_tokens.pt"

    # ---- Load or build token tensor ----------------------------------------
    if cache_file.exists() and not config.force_refresh:
        print(f"Loading cached tokens from {cache_file}")
        all_tokens = torch.load(cache_file)
        print(f"  Total tokens: {len(all_tokens):,}")
    else:
        all_texts: List[str] = []

        if config.use_sec_filings:
            print("\nCollecting SEC EDGAR filings...")
            sec = SECEdgarDownloader(config.raw_dir)
            sec_texts = sec.get_all_filings()
            all_texts.extend(sec_texts)
            print(f"  Total SEC sections: {len(sec_texts)}")

        if config.use_gutenberg:
            print("\nCollecting Project Gutenberg books...")
            gb = GutenbergDownloader(config.raw_dir)
            gb_texts = gb.get_all_texts(max_books=8)
            all_texts.extend(gb_texts)
            print(f"  Total Gutenberg chunks: {len(gb_texts)}")

        if config.use_phrasebank:
            pb = FinancialPhraseBank(config.raw_dir)
            samples = pb.get_samples()
            all_texts.extend(f"Sentiment: {s['text']} -> {s['sentiment']}" for s in samples)
            print(f"\n  PhraseBank samples: {len(samples)}")

        if config.use_synthetic:
            gen = SyntheticFinanceGenerator()
            synthetic = gen.generate_batch(500)
            all_texts.extend(synthetic)
            print(f"  Synthetic samples: {len(synthetic)}")

        # Tokenize
        print(f"\nTokenizing {len(all_texts)} texts...")
        token_list: List[int] = []
        eos_id = tokenizer.vocab.get("<EOS>", 3)
        for text in all_texts:
            token_list.extend(tokenizer.encode(text))
            token_list.append(eos_id)

        all_tokens = torch.tensor(token_list, dtype=torch.long)
        print(f"  Total tokens: {len(all_tokens):,}")

        torch.save(all_tokens, cache_file)
        print(f"  Cached to {cache_file}")

    # ---- Build dataset and dataloader --------------------------------------
    if split == "train":
        dataset = FinanceDataset(all_tokens, config.seq_length, start_frac=0.0, end_frac=0.9)
    else:
        dataset = FinanceDataset(all_tokens, config.seq_length, start_frac=0.9, end_frac=1.0)

    print(f"\n{split} split: {len(dataset):,} sequences of length {config.seq_length}")

    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=(split == "train"),
        num_workers=0,
        pin_memory=False,
    )


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("FINANCIAL DATA PIPELINE TEST")
    print("=" * 60)

    # Quick smoke test without a real tokenizer
    class _FakeTok:
        vocab = {"<EOS>": 3}
        _VOCAB_SIZE = 8000
        def encode(self, text):
            return [hash(w) % self._VOCAB_SIZE for w in text.split()]

    config = FinanceDataConfig(
        data_dir="./data",
        raw_dir="./data/raw",
        processed_dir="./data/processed",
        seq_length=128,
        batch_size=4,
        force_refresh=False,
    )

    tok = _FakeTok()
    train_loader = create_dataloader(tok, config, split="train")
    val_loader   = create_dataloader(tok, config, split="val")

    x, y = next(iter(train_loader))
    print(f"\nSample batch — input shape: {x.shape}, target shape: {y.shape}")
    print("Pipeline OK.")
