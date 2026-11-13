"""
Byte-Pair Encoding (BPE) Tokenizer - Built from scratch

This is how GPT-2/3/4 tokenize text:
1. Start with character-level tokens
2. Count adjacent pair frequencies
3. Merge the most frequent pair into a new token
4. Repeat until the vocab size is reached

Implementation notes:
- Training updates pair counts incrementally (only words that contain the
  merged pair are touched), so learning thousands of merges stays fast.
- Optional number normalization (`normalize_numbers=True`) replaces dollar
  amounts, percentages and other numbers with the atomic tokens <USD>,
  <PCT> and <NUM> before BPE, so the model learns "revenue rose <PCT>"
  instead of memorising digit fragments. Four-digit years (1900-2099) are
  kept as text, since they carry meaning.
- Encoding uses merge *ranks* (GPT-2 style): repeatedly merge the
  lowest-ranked pair present in the word. This produces exactly the same
  tokens as applying every merge in training order, but costs
  O(len(word)^2) instead of O(num_merges * len(word)). Encoded words are
  cached.
"""

import re
import json
import heapq
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
from pathlib import Path


SPECIAL_TOKENS: Dict[str, int] = {
    "<PAD>": 0,
    "<UNK>": 1,
    "<BOS>": 2,  # Beginning of sequence
    "<EOS>": 3,  # End of sequence
    "<SEP>": 4,  # Separator (reserved)
    "<NUM>": 5,  # Reserved for number normalization (not emitted by encode)
    "<PCT>": 6,  # Reserved
    "<USD>": 7,  # Reserved
}

PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3

# Pre-tokenization: split into words, keeping a leading space attached
PRETOKENIZE_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+"""

NUMBER_TOKENS = ("<NUM>", "<PCT>", "<USD>")

_NUM = r"\d+(?:,\d{3})*(?:\.\d+)?|\.\d+"
_SCALE = r"(?:\s*(?:thousand|million|billion|trillion|bn|mm|[kmb])\b)?"
_NUMBER_RE = re.compile(
    rf"(?P<usd>(?:US)?\$\s?(?:{_NUM}){_SCALE})"
    rf"|(?P<pct>(?:{_NUM})\s?(?:%|percent\b|per\s?cent\b))"
    rf"|(?P<year>\b(?:19|20)\d{{2}}\b)"
    rf"|(?P<num>(?<![\w.])(?:{_NUM}){_SCALE}(?!\w|[.,\-]\w))",
    re.IGNORECASE,
)
_SPECIAL_SPLIT_RE = re.compile(r"( ?)(<NUM>|<PCT>|<USD>)")


def normalize_numbers(text: str) -> str:
    """Replace numeric expressions with <USD>/<PCT>/<NUM>; keep years."""
    def repl(m: re.Match) -> str:
        if m.group("year"):
            return m.group(0)
        if m.group("usd"):
            return "<USD>"
        if m.group("pct"):
            return "<PCT>"
        return "<NUM>"
    return _NUMBER_RE.sub(repl, text)


class BPETokenizer:
    """
    Byte-Pair Encoding tokenizer trained on financial text.

    - vocab: token string -> token id
    - merges: ordered list of (left, right) merge rules
    """

    def __init__(self, vocab_size: int = 8000, normalize_numbers: bool = False):
        self.vocab_size = vocab_size
        self.normalize_numbers = normalize_numbers
        self.vocab: Dict[str, int] = {}
        self.inverse_vocab: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        self.special_tokens = dict(SPECIAL_TOKENS)
        self.pattern = re.compile(PRETOKENIZE_PATTERN)
        self._ranks: Dict[Tuple[str, str], int] = {}
        self._cache: Dict[str, List[int]] = {}

    # ------------------------------------------------------------------ ids
    @property
    def pad_id(self) -> int:
        return self.vocab.get("<PAD>", PAD_ID)

    @property
    def bos_id(self) -> int:
        return self.vocab.get("<BOS>", BOS_ID)

    @property
    def eos_id(self) -> int:
        return self.vocab.get("<EOS>", EOS_ID)

    @property
    def unk_id(self) -> int:
        return self.vocab.get("<UNK>", UNK_ID)

    def __len__(self) -> int:
        return len(self.vocab)

    def _rebuild_lookups(self) -> None:
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        self._ranks = {pair: i for i, pair in enumerate(self.merges)}
        self._cache = {}

    # ------------------------------------------------------------- training
    def train(self, texts: List[str], verbose: bool = True) -> None:
        """
        Learn BPE merges from a corpus.

        Pair counts are maintained incrementally: after each merge only the
        words containing the merged pair are re-counted.
        """
        if verbose:
            print("Step 1: Pre-tokenizing corpus...")

        word_counts: Dict[str, int] = defaultdict(int)
        for text in texts:
            for piece, is_special in self._segments(text):
                if not is_special:
                    for word in self.pattern.findall(piece):
                        word_counts[word] += 1

        words: List[List[str]] = [list(w) for w in word_counts]
        freqs: List[int] = list(word_counts.values())

        if verbose:
            print(f"   Found {len(words):,} unique words")

        # Vocab = special tokens + characters
        self.vocab = dict(self.special_tokens)
        chars = sorted({c for w in words for c in w})
        for c in chars:
            if c not in self.vocab:
                self.vocab[c] = len(self.vocab)
        self.merges = []

        num_merges = self.vocab_size - len(self.vocab)
        if verbose:
            print(f"Step 2: Learning up to {num_merges:,} merges...")

        # pair -> total frequency, pair -> set of word indices containing it
        pair_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        pair_words: Dict[Tuple[str, str], set] = defaultdict(set)
        for idx, (w, f) in enumerate(zip(words, freqs)):
            for pair in zip(w, w[1:]):
                pair_counts[pair] += f
                pair_words[pair].add(idx)

        # Max-heap with lazy invalidation. Ties broken by pair (deterministic).
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        for i in range(num_merges):
            best = None
            while heap:
                neg_c, pair = heapq.heappop(heap)
                if pair_counts.get(pair, 0) == -neg_c and -neg_c > 0:
                    best = pair
                    break
            if best is None:
                break

            freq_best = pair_counts[best]
            new_token = best[0] + best[1]
            self.merges.append(best)
            if new_token not in self.vocab:
                self.vocab[new_token] = len(self.vocab)

            touched = set()
            for idx in list(pair_words[best]):
                w, f = words[idx], freqs[idx]
                # Remove this word's old pair contributions
                for pair in zip(w, w[1:]):
                    pair_counts[pair] -= f
                    touched.add(pair)
                    pair_words[pair].discard(idx)
                # Merge
                merged, j = [], 0
                while j < len(w):
                    if j < len(w) - 1 and w[j] == best[0] and w[j + 1] == best[1]:
                        merged.append(new_token)
                        j += 2
                    else:
                        merged.append(w[j])
                        j += 1
                words[idx] = merged
                # Add new pair contributions
                for pair in zip(merged, merged[1:]):
                    pair_counts[pair] += f
                    touched.add(pair)
                    pair_words[pair].add(idx)

            for pair in touched:
                c = pair_counts.get(pair, 0)
                if c > 0:
                    heapq.heappush(heap, (-c, pair))
                else:
                    pair_counts.pop(pair, None)
                    pair_words.pop(pair, None)

            if verbose and (i + 1) % 500 == 0:
                print(f"   Merge {i + 1}/{num_merges}: '{best[0]}' + '{best[1]}' "
                      f"-> '{new_token}' (freq: {freq_best})")

        self._rebuild_lookups()
        if verbose:
            print(f"Step 3: Final vocab size: {len(self.vocab):,}")

    # ------------------------------------------------------------- encoding
    def _encode_word(self, word: str) -> List[int]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached

        parts = list(word)
        ranks = self._ranks
        while len(parts) > 1:
            best_rank, best_i = None, -1
            for i in range(len(parts) - 1):
                r = ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_rank is None:
                break
            left, right = parts[best_i], parts[best_i + 1]
            merged, i = [], 0
            while i < len(parts):
                if i < len(parts) - 1 and parts[i] == left and parts[i + 1] == right:
                    merged.append(left + right)
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged

        unk = self.unk_id
        ids = [self.vocab.get(p, unk) for p in parts]
        if len(self._cache) < 200_000:
            self._cache[word] = ids
        return ids

    def _segments(self, text: str):
        """
        Yield (piece, is_special) segments of lowercased text. With number
        normalization on, <NUM>/<PCT>/<USD> come out as atomic segments and
        the single space before each one is absorbed into it.
        """
        if not self.normalize_numbers:
            yield text.lower(), False
            return
        text = normalize_numbers(text)
        pos = 0
        for m in _SPECIAL_SPLIT_RE.finditer(text):
            if m.start() > pos:
                yield text[pos:m.start()].lower(), False
            yield m.group(2), True
            pos = m.end()
        if pos < len(text):
            yield text[pos:].lower(), False

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """Encode text to token IDs (text is lowercased)."""
        ids: List[int] = [self.bos_id] if add_bos else []
        for piece, is_special in self._segments(text):
            if is_special:
                ids.append(self.vocab.get(piece, self.unk_id))
                continue
            for word in self.pattern.findall(piece):
                ids.extend(self._encode_word(word))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, token_ids: List[int], skip_special: bool = True) -> str:
        """
        Decode token IDs back to text. Control tokens (<PAD>, <BOS>, ...) are
        dropped when skip_special; number placeholders are always shown, with
        the space that encoding absorbed put back.
        """
        out: List[str] = []
        for i in token_ids:
            tok = self.inverse_vocab.get(int(i))
            if tok is None:
                continue
            if tok in NUMBER_TOKENS:
                if out and not out[-1].endswith((" ", "\n", "(", "$")):
                    tok = " " + tok
            elif skip_special and tok in self.special_tokens:
                continue
            out.append(tok)
        return "".join(out)

    def id_to_token(self, i: int) -> str:
        return self.inverse_vocab.get(int(i), "<UNK>")

    # ---------------------------------------------------------- persistence
    def save(self, path: str) -> None:
        data = {"vocab": self.vocab, "merges": self.merges, "vocab_size": self.vocab_size,
                "normalize_numbers": self.normalize_numbers}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Saved tokenizer to {path}")

    def load(self, path: str) -> "BPETokenizer":
        with open(path, "r") as f:
            data = json.load(f)
        self.vocab = {k: int(v) for k, v in data["vocab"].items()}
        self.merges = [tuple(m) for m in data["merges"]]
        self.vocab_size = data.get("vocab_size", len(self.vocab))
        self.normalize_numbers = bool(data.get("normalize_numbers", False))
        self._rebuild_lookups()
        print(f"Loaded tokenizer with vocab size {len(self.vocab):,}"
              + (" (number normalization on)" if self.normalize_numbers else ""))
        return self

    @classmethod
    def from_file(cls, path: str) -> "BPETokenizer":
        return cls().load(path)


if __name__ == "__main__":
    sample_texts = [
        "Apple reported quarterly revenue of $89.5 billion, up 8% year over year.",
        "The company's earnings per share exceeded analyst expectations.",
        "Revenue growth was driven by strong iPhone sales in emerging markets.",
        "Operating margin improved to 29.8% compared to 27.3% last quarter.",
        "The board declared a quarterly dividend of $0.24 per share.",
    ] * 100

    tokenizer = BPETokenizer(vocab_size=500, normalize_numbers=True)
    tokenizer.train(sample_texts)

    test_text = "Apple's quarterly revenue increased by 12%."
    encoded = tokenizer.encode(test_text)
    print(f"\nOriginal:  {test_text}")
    print(f"Token IDs: {encoded}")
    print(f"Decoded:   {tokenizer.decode(encoded)}")
    print(f"Tokens:    {[tokenizer.id_to_token(i) for i in encoded]}")
