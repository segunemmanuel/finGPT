"""
Ask questions about a real SEC filing (retrieval-augmented generation).

A ~14M-parameter model can't memorise facts about companies, but it can work
from text placed in its prompt. Pipeline:

    filing (ticker or local file)
      -> clean text -> overlapping ~120-word passages
      -> BM25 retrieval of the passages most relevant to the question
      -> extractive answer: the best-matching sentences, quoted verbatim
      -> generative answer: the model continues an instruction prompt that
         contains the retrieved context (fits inside the context window)

Sources are always returned so every answer can be checked. BM25 is
implemented here from scratch (no search library needed).

    python ask.py --ticker AAPL --question "What are the main risks?"
    python ask.py --file my_10k.htm
"""

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

STOPWORDS = frozenset("""
a an and are as at be been but by can could did do does for from had has have how i if in into
is it its may might of on or our over such than that the their them then there these they this
those to under up was we were what when where which while who why will with would you your
company company's
""".split())

QA_INSTRUCTION = "Answer the question using the context."


def build_qa_prompt(context: str, question: str) -> str:
    """Prompt format shared by fine-tuning and inference."""
    return (f"### Instruction: {QA_INSTRUCTION}\nContext: {context.strip()}\n"
            f"Question: {question.strip()}\n### Response:")


def _stem(w: str) -> str:
    for suf in ("ization", "ations", "ation", "ments", "ment", "ities", "ity", "ings", "ing",
                "ies", "ied", "ed", "es", "ly", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf in ("ies", "ied") else "")
    return w


def terms(text: str) -> List[str]:
    """Lowercase, drop stopwords and very short tokens, light suffix stemming."""
    return [_stem(w) for w in re.findall(r"[a-z][a-z0-9&\-]+", text.lower())
            if w not in STOPWORDS and len(w) > 2]


_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_RE.split(text) if len(s.strip()) > 25]


class BM25:
    """Okapi BM25 ranking (Robertson & Zaragoza, 2009)."""

    def __init__(self, docs: Sequence[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: List[str], i: int) -> float:
        doc, length, s = self.docs[i], self.lengths[i], 0.0
        for t in set(query):
            tf = doc.get(t, 0)
            if tf:
                s += self.idf[t] * tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * length / self.avg_len))
        return s

    def top(self, query: List[str], k: int) -> List[Tuple[int, float]]:
        scored = [(i, self.score(query, i)) for i in range(len(self.docs))]
        scored = [x for x in scored if x[1] > 0]
        return sorted(scored, key=lambda x: -x[1])[:k]


@dataclass
class Passage:
    text: str
    section: str = ""
    index: int = 0


@dataclass
class FilingIndex:
    """A searchable filing: passages plus a BM25 index over them."""
    passages: List[Passage]
    title: str = "document"
    _bm25: BM25 = field(init=False, repr=False)

    def __post_init__(self):
        if not self.passages:
            raise ValueError("No text found to index")
        self._bm25 = BM25([terms(p.text) for p in self.passages])

    # ------------------------------------------------------------ building
    @classmethod
    def from_text(cls, text: str, title: str = "document", words: int = 120,
                  overlap: int = 30) -> "FilingIndex":
        """Chunk text into overlapping passages, tracking the current section."""
        section_re = re.compile(r"^\s*item\s+\d+[a-z]?\.?\s+(.{3,80})$", re.IGNORECASE)
        passages: List[Passage] = []
        section, buf = "", []

        def flush():
            step = max(words - overlap, 1)
            for start in range(0, max(len(buf) - overlap, 1), step):
                chunk = " ".join(buf[start:start + words])
                if len(chunk) > 80:
                    passages.append(Passage(chunk, section, len(passages)))

        for line in text.split("\n"):
            m = section_re.match(line)
            if m and len(line) < 120:
                flush()
                buf = []
                section = line.strip()
                continue
            buf.extend(line.split())
        flush()
        return cls(passages, title)

    @classmethod
    def from_file(cls, path: str) -> "FilingIndex":
        from src.data.dataset import TextCleaner
        raw = Path(path).read_text(encoding="utf-8", errors="ignore")
        is_html = "<html" in raw[:5000].lower() or "<div" in raw[:5000].lower()
        return cls.from_text(TextCleaner().clean(raw, is_html=is_html), title=Path(path).name)

    @classmethod
    def from_ticker(cls, ticker: str, form: str = "10-K", data_dir: str = "./data/raw",
                    offline: bool = False) -> "FilingIndex":
        """Index a company's most recent filing of `form` (downloaded and cached)."""
        from src.data.dataset import SECEdgarDownloader
        sec = SECEdgarDownloader(data_dir, offline=offline)
        cik = sec.cik_for(ticker)
        if cik is None:
            raise ValueError(f"Unknown ticker {ticker!r}")
        filings = sec.list_filings(cik, form, 1)
        if not filings:
            raise LookupError(f"No {form} found for {ticker} (offline={offline})")
        raw = sec.fetch_filing_text(cik, filings[0])
        if not raw:
            raise LookupError(f"Could not download the {form} for {ticker}")
        title = f"{ticker.upper()} {form} filed {filings[0].get('date') or '?'}"
        return cls.from_text(sec.clean_filing(raw), title=title)

    # ----------------------------------------------------------- retrieval
    def search(self, question: str, k: int = 4) -> List[Tuple[Passage, float]]:
        return [(self.passages[i], s) for i, s in self._bm25.top(terms(question), k)]

    def extract(self, question: str, hits: List[Tuple[Passage, float]], n: int = 3) -> List[str]:
        """Best-matching sentences from the retrieved passages, in document order."""
        sents: List[Tuple[int, int, str]] = []
        for p, _ in hits:
            for j, s in enumerate(split_sentences(p.text)):
                sents.append((p.index, j, s))
        if not sents:
            return []
        bm = BM25([terms(s) for _, _, s in sents])
        q = terms(question)
        best = bm.top(q, n * 3)
        chosen, seen = [], set()
        for i, _ in best:
            key = sents[i][2][:60]
            if key not in seen:
                seen.add(key)
                chosen.append(sents[i])
            if len(chosen) == n:
                break
        return [s for _, _, s in sorted(chosen)]


def answer(
    index: FilingIndex,
    question: str,
    model=None,
    tokenizer=None,
    k: int = 4,
    max_new_tokens: int = 80,
    temperature: float = 0.3,
    top_k: int = 10,
) -> Dict:
    """
    Retrieve, extract and (if a model is given) generate.

    Returns {"question", "title", "extractive", "generated", "sources"}.
    """
    hits = index.search(question, k)
    result: Dict = {
        "question": question,
        "title": index.title,
        "extractive": " ".join(index.extract(question, hits)),
        "generated": None,
        "sources": [{"section": p.section, "score": round(s, 2), "text": p.text} for p, s in hits],
    }
    if not hits:
        result["extractive"] = "No relevant passage found in this filing."
        return result

    if model is not None and tokenizer is not None:
        from src.inference import generate_text
        budget = model.config.max_seq_len - max_new_tokens - 8
        # Most relevant passages first; stop adding when the prompt would overflow
        context_parts: List[str] = []
        for p, _ in hits:
            trial = build_qa_prompt(" ".join(context_parts + [p.text]), question)
            if len(tokenizer.encode(trial)) + 1 > budget:
                break
            context_parts.append(p.text)
        if not context_parts:  # even one passage is too long: trim it by words
            words = hits[0][0].text.split()
            while words and len(tokenizer.encode(build_qa_prompt(" ".join(words), question))) + 1 > budget:
                words = words[: int(len(words) * 0.8)]
            context_parts = [" ".join(words)]
        prompt = build_qa_prompt(" ".join(context_parts), question)
        result["generated"] = generate_text(
            model, tokenizer, prompt, max_new_tokens=max_new_tokens, temperature=temperature,
            top_k=top_k, include_prompt=False, seed=0).strip()
    return result
