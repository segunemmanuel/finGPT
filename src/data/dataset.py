"""
Financial Data Pipeline

Sources (free and accessible):
1. SEC EDGAR - 10-K and 10-Q filings for a configurable set of companies
   (default: ~50 large S&P 500 names), several years each, via the public API
2. Project Gutenberg - public-domain finance/economics books
3. Financial PhraseBank - ~2,200-4,800 labelled sentiment sentences
   (Malo et al., 2014; CC BY-NC-SA 3.0), with a deterministic held-out
   test split; falls back to a small built-in sample when offline
4. Synthetic - template-generated augmentation

Filings repeat a lot of boilerplate from year to year, so paragraphs are
de-duplicated (after normalizing case, whitespace and digits) before
tokenization. Downloads are cached in raw_dir; tokens are cached in
processed_dir, keyed by both the tokenizer and the data configuration.
"""

import html
import os
import re
import json
import hashlib
import time
import random
import requests
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import asdict, dataclass, field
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

    # SEC EDGAR
    sec_tickers: Optional[List[str]] = None       # None = DEFAULT_TICKERS
    sec_forms: Tuple[str, ...] = ("10-K", "10-Q")
    sec_filings_per_form: int = 4                 # most recent N per company and form
    dedup_paragraphs: bool = True

    # Financial PhraseBank: "AllAgree" | "75Agree" | "66Agree" | "50Agree"
    phrasebank_agreement: str = "AllAgree"
    phrasebank_test_fraction: float = 0.2

    num_synthetic: int = 500
    gutenberg_max_books: int = 8

    # Split / reproducibility
    val_fraction: float = 0.1
    seed: int = 1337

    # Network / cache control
    offline: bool = False        # Only use files already cached on disk
    force_refresh: bool = False  # Set True to re-tokenize (downloads stay cached)


# ---------------------------------------------------------------------------
# Text Cleaning
# ---------------------------------------------------------------------------

class TextCleaner:
    """Shared text cleaning utilities for all data sources."""

    # Gutenberg header/footer markers
    _GB_START = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.IGNORECASE | re.DOTALL)
    _GB_END   = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG.*",          re.IGNORECASE | re.DOTALL)

    # HTML
    _HTML_TAG    = re.compile(r"<[^>]+>")
    _DROP_BLOCKS = re.compile(r"<(script|style|ix:header|head)\b.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
    _HIDDEN      = re.compile(r"<div[^>]*display:\s*none[^>]*>.*?</div>", re.IGNORECASE | re.DOTALL)
    _BLOCK_END   = re.compile(r"</(p|div|tr|li|h[1-6]|table|section)\s*>|<br\s*/?>", re.IGNORECASE)
    _CELL_END    = re.compile(r"</t[dh]\s*>", re.IGNORECASE)

    # SEC boilerplate patterns
    _PAGE_NUM  = re.compile(r"\n\s*\d+\s*\n")           # lone page numbers
    _TOC_LINE  = re.compile(r"\.{5,}.*?\d+\s*\n")       # "Section ......... 12"

    def clean_html(self, text: str) -> str:
        """
        HTML/iXBRL -> plain text. Hidden XBRL metadata, scripts and styles are
        dropped; inline XBRL facts (e.g. <ix:nonFraction>394,328</...>) keep
        their visible text. Block-level tags become paragraph breaks.
        """
        text = self._DROP_BLOCKS.sub(" ", text)
        text = self._HIDDEN.sub(" ", text)
        text = self._BLOCK_END.sub("\n\n", text)
        text = self._CELL_END.sub(" | ", text)
        text = self._HTML_TAG.sub("", text)
        text = html.unescape(text).replace("\xa0", " ")
        # Collapse table rows that are mostly separators / numbers
        lines = []
        for line in text.split("\n"):
            stripped = line.strip(" |")
            letters = sum(c.isalpha() for c in stripped)
            if stripped and letters < 0.3 * len(stripped) and len(stripped) > 20:
                continue
            lines.append(re.sub(r"(\s*\|\s*)+", " | ", stripped) if "|" in stripped else stripped)
        return "\n".join(lines)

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

# Large, liquid companies across sectors. CIKs are resolved from SEC's
# ticker map (company_tickers.json); KNOWN_CIKS works without that file.
DEFAULT_TICKERS: List[str] = [
    # Tech / communication
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "ORCL", "CSCO", "INTC", "IBM",
    "ADBE", "CRM", "QCOM", "TXN", "NFLX", "DIS", "VZ", "T",
    # Financials
    "JPM", "BAC", "WFC", "C", "GS", "MS", "AXP", "BLK", "SCHW", "USB",
    # Healthcare
    "JNJ", "PFE", "MRK", "ABBV", "UNH", "LLY", "TMO", "ABT", "MDT", "AMGN",
    # Consumer / industrial / energy
    "WMT", "PG", "KO", "PEP", "COST", "HD", "MCD", "NKE", "XOM", "CVX",
    "CAT", "BA", "HON", "GE", "UPS",
]
KNOWN_CIKS: Dict[str, int] = {
    "AAPL": 320193, "MSFT": 789019, "JPM": 19617, "BAC": 70858,
    "WMT": 104169, "JNJ": 200406, "GOOGL": 1652044, "AMZN": 1018724,
}


class SECEdgarDownloader:
    """
    Download real SEC filings from EDGAR.

    10-K = annual report, 10-Q = quarterly report.

    Uses the public data.sec.gov JSON API - no API key required.
    SEC policy: max 10 requests/second and a User-Agent with contact info.
    """

    SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
    TICKERS_URL     = "https://www.sec.gov/files/company_tickers.json"
    INDEX_URL       = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/index.json"
    ARCHIVE_BASE    = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/{filename}"

    # Kept for backward compatibility
    COMPANIES = KNOWN_CIKS

    SECTION_HEADERS = [
        "management.{0,10}discussion",
        "results of operations",
        "risk factors",
        "liquidity and capital",
        "quantitative.*qualitative.*market risk",
        "critical accounting",
    ]

    def __init__(self, data_dir: str, offline: bool = False, user_agent: Optional[str] = None):
        self.data_dir = Path(data_dir) / "sec"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        # SEC asks for a real contact in the User-Agent; set SEC_USER_AGENT,
        # e.g. "Jane Doe jane@example.com".
        ua = user_agent or os.environ.get("SEC_USER_AGENT") or "FinanceGPT research project admin@example.com"
        self.headers = {"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}
        self._section_re = re.compile("|".join(self.SECTION_HEADERS), re.IGNORECASE)
        self._ticker_map: Optional[Dict[str, int]] = None

    # ------------------------------------------------------------- network
    def _get(self, url: str, retries: int = 3) -> Optional[requests.Response]:
        if self.offline:
            return None
        for attempt in range(retries):
            try:
                time.sleep(0.12)  # Stay under 10 req/sec
                r = requests.get(url, headers=self.headers, timeout=30)
                if r.status_code == 200:
                    return r
                if r.status_code in (403, 429, 503):
                    time.sleep(2 ** attempt)
                else:
                    return None
            except requests.RequestException:
                time.sleep(1)
        return None

    def _cached_json(self, cache_path: Path, url: str) -> Optional[dict]:
        if cache_path.exists():
            try:
                return json.loads(cache_path.read_text())
            except json.JSONDecodeError:
                cache_path.unlink()
        r = self._get(url)
        if not r:
            return None
        try:
            data = r.json()
        except ValueError:
            return None
        cache_path.write_text(json.dumps(data))
        return data

    # ------------------------------------------------------------- lookups
    def cik_for(self, ticker: str) -> Optional[int]:
        """Resolve a ticker to its CIK (SEC ticker map, then KNOWN_CIKS)."""
        ticker = ticker.upper().replace(".", "-")
        if self._ticker_map is None:
            data = self._cached_json(self.data_dir / "company_tickers.json", self.TICKERS_URL) or {}
            self._ticker_map = {str(v["ticker"]).upper(): int(v["cik_str"])
                                for v in data.values() if isinstance(v, dict) and "ticker" in v}
        return self._ticker_map.get(ticker) or KNOWN_CIKS.get(ticker)

    def _submissions(self, cik: int) -> dict:
        return self._cached_json(self.data_dir / f"submissions_{cik}.json",
                                 self.SUBMISSIONS_URL.format(cik=cik)) or {}

    def list_filings(self, cik: int, form_type: str = "10-K", max_filings: int = 3) -> List[Dict[str, str]]:
        """Most recent filings of one form: [{accession, primary_document, date}]."""
        recent = self._submissions(cik).get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        accs = recent.get("accessionNumber", [])
        docs = recent.get("primaryDocument", [None] * len(forms))
        dates = recent.get("filingDate", [""] * len(forms))
        out = []
        for form, acc, doc, date in zip(forms, accs, docs, dates):
            if form == form_type:
                out.append({"accession": acc.replace("-", ""), "primary_document": doc, "date": date})
                if len(out) >= max_filings:
                    break
        return out

    def _get_accession_numbers(self, cik: int, form_type: str = "10-K", max_filings: int = 3) -> List[str]:
        return [f["accession"] for f in self.list_filings(cik, form_type, max_filings)]

    def _get_primary_document(self, cik: int, acc_nodash: str) -> Optional[str]:
        """Fallback when submissions JSON lacks primaryDocument: scan the filing index."""
        r = self._get(self.INDEX_URL.format(cik=cik, acc_nodash=acc_nodash))
        if not r:
            return None
        try:
            for item in r.json().get("directory", {}).get("item", []):
                name = item.get("name", "")
                if name.endswith((".htm", ".txt")) and not any(
                        x in name.lower() for x in ["ex", "exhibit", "xsd", "cal", "def", "lab", "pre", "index"]):
                    return name
        except Exception:
            pass
        return None

    # ------------------------------------------------------------- content
    def _extract_sections(self, text: str) -> List[str]:
        """Split filing text into the narrative sections we care about."""
        sections: List[str] = []
        current: List[str] = []
        for line in text.split("\n"):
            if self._section_re.search(line) and len(line.strip()) < 120:
                block = "\n".join(current).strip()
                if len(block) >= 200:
                    sections.append(block)
                current = [line]
            else:
                current.append(line)
        block = "\n".join(current).strip()
        if len(block) >= 200:
            sections.append(block)
        return sections

    def fetch_filing_text(self, cik: int, filing: Dict[str, str]) -> Optional[str]:
        """Raw text of one filing's primary document (cached on disk)."""
        acc = filing["accession"]
        cache_path = self.data_dir / f"{cik}_{acc}.txt"
        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8", errors="ignore")
        filename = filing.get("primary_document") or self._get_primary_document(cik, acc)
        if not filename:
            return None
        r = self._get(self.ARCHIVE_BASE.format(cik=cik, acc_nodash=acc, filename=filename))
        if not r:
            return None
        cache_path.write_text(r.text, encoding="utf-8", errors="ignore")
        return r.text

    def clean_filing(self, raw: str) -> str:
        is_html = "<html" in raw[:5000].lower() or "<document" in raw[:5000].lower()
        return _cleaner.clean(raw, is_html=is_html)

    def download_filing(self, ticker: str, cik: int, forms: Tuple[str, ...] = ("10-K",),
                        per_form: int = 3) -> List[str]:
        """Narrative sections from a company's recent filings."""
        texts: List[str] = []
        for form in forms:
            for filing in self.list_filings(cik, form, per_form):
                raw = self.fetch_filing_text(cik, filing)
                if raw:
                    texts.extend(self._extract_sections(self.clean_filing(raw)))
        return texts

    def get_all_filings(self, tickers: Optional[List[str]] = None,
                        forms: Tuple[str, ...] = ("10-K", "10-Q"), per_form: int = 4) -> List[str]:
        """Download filings for every ticker; unknown tickers are skipped."""
        all_texts: List[str] = []
        for ticker in tickers or DEFAULT_TICKERS:
            cik = self.cik_for(ticker)
            if cik is None:
                print(f"  SEC: {ticker}: unknown ticker (no CIK), skipped")
                continue
            print(f"  SEC: fetching {ticker} (CIK {cik})...", end=" ", flush=True)
            sections = self.download_filing(ticker, cik, forms, per_form)
            print(f"{len(sections)} sections")
            all_texts.extend(sections)
        return all_texts

    def get_sample_filings(self) -> List[str]:
        """Backward-compatible alias."""
        return self.get_all_filings()


def dedup_paragraphs(texts: List[str], min_len: int = 80) -> Tuple[List[str], int]:
    """
    Drop paragraphs seen before (case/whitespace/digit-insensitive), so
    boilerplate repeated across years and quarters is trained on once.
    Returns (texts, number_of_paragraphs_removed).
    """
    seen: set = set()
    out: List[str] = []
    removed = 0
    for text in texts:
        kept = []
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if not para:
                continue
            key = re.sub(r"\d+", "0", re.sub(r"\s+", " ", para.lower()))
            h = hashlib.sha1(key.encode()).digest()
            if len(para) >= min_len and h in seen:
                removed += 1
                continue
            seen.add(h)
            kept.append(para)
        if kept:
            out.append("\n\n".join(kept))
    return out, removed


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

    def __init__(self, data_dir: str, offline: bool = False):
        self.data_dir = Path(data_dir) / "gutenberg"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        self.headers = {"User-Agent": "FinanceGPT Educational Project"}

    def _get(self, url: str) -> Optional[requests.Response]:
        if self.offline:
            return None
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
        if not book_ids:  # offline or API down: use whatever is cached
            book_ids = sorted(int(p.stem) for p in self.data_dir.glob("*.txt") if p.stem.isdigit())[:max_books]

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

_BUILTIN_PHRASEBANK = [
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


class FinancialPhraseBank:
    """
    Financial PhraseBank (Malo et al., 2014): sentences from financial news
    labelled positive / negative / neutral by 5-8 annotators.

    The agreement level picks the subset ("AllAgree" ~2.3k sentences,
    "50Agree" ~4.8k). Licence: CC BY-NC-SA 3.0 (non-commercial).
    Downloaded once from the Hugging Face hub and cached; if unavailable,
    a small built-in sample is used so the pipeline still runs.
    """

    URL = ("https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/"
           "data/FinancialPhraseBank-v1.0.zip")
    AGREEMENTS = ("AllAgree", "75Agree", "66Agree", "50Agree")

    def __init__(self, data_dir: str, agreement: str = "AllAgree", offline: bool = False,
                 test_fraction: float = 0.2):
        if agreement not in self.AGREEMENTS:
            raise ValueError(f"agreement must be one of {self.AGREEMENTS}")
        self.data_dir = Path(data_dir) / "phrasebank"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.agreement = agreement
        self.offline = offline
        self.test_fraction = test_fraction
        self.is_builtin = False

    def _download(self) -> Optional[Path]:
        target = self.data_dir / f"Sentences_{self.agreement}.txt"
        if target.exists():
            return target
        if self.offline:
            return None
        try:
            r = requests.get(self.URL, timeout=60, headers={"User-Agent": "FinanceGPT research"})
            if r.status_code != 200:
                return None
            import io
            import zipfile
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                for name in zf.namelist():
                    fname = Path(name).name
                    if fname.startswith("Sentences_") and fname.endswith(".txt"):
                        (self.data_dir / fname).write_bytes(zf.read(name))
        except Exception as e:  # network or archive problems: fall back
            print(f"  PhraseBank download failed ({e.__class__.__name__}); using built-in sample")
            return None
        return target if target.exists() else None

    @staticmethod
    def parse(raw: str) -> List[Dict[str, str]]:
        """Parse 'sentence@label' lines."""
        out = []
        for line in raw.splitlines():
            if "@" not in line:
                continue
            text, label = line.rsplit("@", 1)
            label = label.strip().lower()
            if label in ("positive", "negative", "neutral") and text.strip():
                out.append({"text": text.strip(), "sentiment": label})
        return out

    def load(self) -> List[Dict[str, str]]:
        path = self._download()
        if path is None:
            self.is_builtin = True
            return [dict(x) for x in _BUILTIN_PHRASEBANK]
        return self.parse(path.read_bytes().decode("latin-1"))

    def _in_test(self, text: str) -> bool:
        h = int(hashlib.md5(text.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return h < self.test_fraction

    def split(self) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
        """Deterministic (train, test) split by sentence hash."""
        data = self.load()
        if self.is_builtin:  # too small to split meaningfully
            return data, []
        train = [d for d in data if not self._in_test(d["text"])]
        test = [d for d in data if self._in_test(d["text"])]
        return train, test

    def get_samples(self) -> List[Dict[str, str]]:
        """Training split (backward-compatible name)."""
        return self.split()[0]


# ---------------------------------------------------------------------------
# Synthetic Generator
# ---------------------------------------------------------------------------

class SyntheticFinanceGenerator:
    """Generate synthetic financial text for training data augmentation."""

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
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
        co  = self.rng.choice(self.companies)
        m   = self.rng.choice(self.metrics)
        d   = self.rng.choice(self.directions)
        pct = self.rng.choice(self.percentages)
        per = self.rng.choice(self.time_periods)
        templates = [
            f"{co} reported that {m} {d} {pct} {per}.",
            f"The company's {m} {d} by {pct} {per}.",
            f"{m.capitalize()} at {co} {d} {pct}.",
            f"For the quarter, {co}'s {m} {d} {pct} {per}.",
        ]
        return self.rng.choice(templates)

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
        return self.rng.choice(qa_pairs)

    def generate_batch(self, size: int = 100) -> List[str]:
        examples = []
        for _ in range(size):
            r = self.rng.random()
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
# Corpus assembly
# ---------------------------------------------------------------------------

def collect_texts(config: FinanceDataConfig, verbose: bool = True) -> List[str]:
    """Gather raw training documents from every enabled source."""
    log = print if verbose else (lambda *a, **k: None)
    texts: List[str] = []

    if config.use_sec_filings:
        log("\nCollecting SEC EDGAR filings...")
        sec_texts = SECEdgarDownloader(config.raw_dir, offline=config.offline).get_all_filings(
            config.sec_tickers, tuple(config.sec_forms), config.sec_filings_per_form)
        if config.dedup_paragraphs:
            sec_texts, removed = dedup_paragraphs(sec_texts)
            log(f"  De-duplicated SEC text: removed {removed:,} repeated paragraphs")
        texts.extend(sec_texts)
        log(f"  Total SEC sections: {len(sec_texts)}")

    if config.use_gutenberg:
        log("\nCollecting Project Gutenberg books...")
        gb_texts = GutenbergDownloader(config.raw_dir, offline=config.offline).get_all_texts(
            max_books=config.gutenberg_max_books)
        texts.extend(gb_texts)
        log(f"  Total Gutenberg chunks: {len(gb_texts)}")

    if config.use_phrasebank:
        pb = FinancialPhraseBank(config.raw_dir, config.phrasebank_agreement, config.offline,
                                 config.phrasebank_test_fraction)
        samples = pb.get_samples()  # training split only; test split is held out
        texts.extend(sentiment_text(s["text"], s["sentiment"]) for s in samples)
        log(f"  PhraseBank samples: {len(samples):,}" + (" (built-in sample)" if pb.is_builtin else ""))

    if config.use_synthetic:
        synthetic = SyntheticFinanceGenerator(seed=config.seed).generate_batch(config.num_synthetic)
        texts.extend(synthetic)
        log(f"  Synthetic samples: {len(synthetic)}")

    return texts


def sentiment_text(text: str, label: str) -> str:
    """Single source of truth for the sentiment prompt format."""
    return f"Sentiment: {text} -> {label}"


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class FinanceDataset(Dataset):
    """
    Fixed-length windows over one long token stream.

    Each item is (x, y) with y shifted one position left of x, so y[t] is the
    token that follows x[t].
    """

    def __init__(self, tokens: torch.Tensor, seq_length: int = 512):
        self.seq_length = seq_length
        self.tokens = tokens
        self.n_sequences = max((len(tokens) - 1) // seq_length, 0)

    def __len__(self) -> int:
        return self.n_sequences

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_length
        chunk = self.tokens[start : start + self.seq_length + 1]
        return chunk[:-1], chunk[1:]


def _tokenizer_fingerprint(tokenizer, config: Optional[FinanceDataConfig] = None) -> str:
    """Hash of the tokenizer plus every data option that changes the corpus."""
    h = hashlib.sha1()
    h.update(json.dumps(sorted(tokenizer.vocab.items())).encode())
    h.update(json.dumps(list(getattr(tokenizer, "merges", []))).encode())
    h.update(str(getattr(tokenizer, "normalize_numbers", False)).encode())
    if config is not None:
        corpus_opts = {k: v for k, v in asdict(config).items()
                       if k not in ("data_dir", "raw_dir", "processed_dir", "seq_length", "batch_size",
                                    "val_fraction", "offline", "force_refresh")}
        h.update(json.dumps(corpus_opts, sort_keys=True, default=list).encode())
    return h.hexdigest()[:10]


def build_token_stream(tokenizer, config: FinanceDataConfig) -> torch.Tensor:
    """
    Tokenize the whole corpus into one 1-D tensor (documents separated by EOS).

    Cached in processed_dir, keyed by a tokenizer fingerprint, so changing the
    tokenizer can never silently reuse stale token ids.
    """
    processed_dir = Path(config.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    cache_file = processed_dir / f"tokens_{_tokenizer_fingerprint(tokenizer, config)}.pt"

    if cache_file.exists() and not config.force_refresh:
        print(f"Loading cached tokens from {cache_file}")
        tokens = torch.load(cache_file, weights_only=True)
        print(f"  Total tokens: {len(tokens):,}")
        return tokens

    texts = collect_texts(config)
    # Shuffle documents (deterministically) so the val split isn't one source
    random.Random(config.seed).shuffle(texts)

    print(f"\nTokenizing {len(texts):,} texts...")
    eos_id = tokenizer.vocab.get("<EOS>", 3)
    ids: List[int] = []
    for text in texts:
        ids.extend(tokenizer.encode(text))
        ids.append(eos_id)

    tokens = torch.tensor(ids, dtype=torch.long)
    print(f"  Total tokens: {len(tokens):,}")
    torch.save(tokens, cache_file)
    print(f"  Cached to {cache_file}")
    return tokens


def create_dataloaders(tokenizer, config: FinanceDataConfig) -> Tuple[DataLoader, DataLoader]:
    """Build (train, val) loaders from a single tokenization pass."""
    tokens = build_token_stream(tokenizer, config)
    n_val = int(len(tokens) * config.val_fraction)
    # Make sure val has at least one full window when there is enough data
    if 0 < n_val < config.seq_length + 1 <= len(tokens) // 2:
        n_val = config.seq_length + 1
    split = len(tokens) - n_val

    train_ds = FinanceDataset(tokens[:split], config.seq_length)
    val_ds = FinanceDataset(tokens[split:], config.seq_length)
    print(f"\ntrain: {len(train_ds):,} sequences | val: {len(val_ds):,} sequences "
          f"(length {config.seq_length})")
    if len(train_ds) == 0:
        raise RuntimeError(
            f"Not enough data for seq_length={config.seq_length}: only {len(tokens):,} tokens.")

    g = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True,
                              generator=g, drop_last=len(train_ds) >= config.batch_size)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)
    return train_loader, val_loader


def create_dataloader(tokenizer, config: FinanceDataConfig, split: str = "train") -> DataLoader:
    """Backward-compatible single-split helper."""
    train_loader, val_loader = create_dataloaders(tokenizer, config)
    return train_loader if split == "train" else val_loader


if __name__ == "__main__":
    import argparse
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.tokenizer.bpe import BPETokenizer

    parser = argparse.ArgumentParser(description="Smoke-test the data pipeline")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    cfg = FinanceDataConfig(seq_length=128, batch_size=4, offline=args.offline,
                            use_sec_filings=not args.offline, use_gutenberg=not args.offline,
                            processed_dir="./data/processed_smoke")
    texts = collect_texts(cfg)
    tok = BPETokenizer(vocab_size=600)
    tok.train(texts, verbose=False)
    train_loader, _ = create_dataloaders(tok, cfg)
    x, y = next(iter(train_loader))
    print(f"\nSample batch: x {tuple(x.shape)}, y {tuple(y.shape)}")
    print("Pipeline OK.")
