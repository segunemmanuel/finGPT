"""
Byte-Pair Encoding (BPE) Tokenizer - Built from scratch

This is how GPT-2/3/4 tokenize text. We'll build it step by step:
1. Start with character-level tokens
2. Count pair frequencies
3. Merge most frequent pairs
4. Repeat until vocab size reached

For FinanceGPT, we'll train on financial text to learn tokens like:
- "revenue", "EBITDA", "quarterly", "bullish", "dividend"
"""

import re
import json
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
from pathlib import Path


class BPETokenizer:
    """
    Byte-Pair Encoding tokenizer trained on financial text.
    
    Key concepts:
    - vocab: mapping from token string -> token id
    - merges: list of (pair_a, pair_b) tuples defining merge rules
    - The order of merges matters - earlier merges are applied first
    """
    
    def __init__(self, vocab_size: int = 8000):
        self.vocab_size = vocab_size
        self.vocab: Dict[str, int] = {}
        self.inverse_vocab: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        
        # Special tokens for finance domain
        self.special_tokens = {
            "<PAD>": 0,
            "<UNK>": 1,
            "<BOS>": 2,  # Beginning of sequence
            "<EOS>": 3,  # End of sequence
            "<SEP>": 4,  # Separator (for Q&A pairs)
            "<NUM>": 5,  # Number placeholder
            "<PCT>": 6,  # Percentage
            "<USD>": 7,  # Dollar amount
        }
        
        # Regex for pre-tokenization (split on whitespace, keep punctuation separate)
        self.pattern = re.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+"""
        )
    
    def _get_stats(self, word_freqs: Dict[Tuple[str, ...], int]) -> Dict[Tuple[str, str], int]:
        """
        Count frequency of adjacent pairs in the corpus.
        
        Example:
            word_freqs = {('r', 'e', 'v', 'e', 'n', 'u', 'e'): 100}
            returns: {('r', 'e'): 100, ('e', 'v'): 100, ('v', 'e'): 100, ...}
        """
        pairs = defaultdict(int)
        for word, freq in word_freqs.items():
            for i in range(len(word) - 1):
                pairs[(word[i], word[i + 1])] += freq
        return pairs
    
    def _merge_pair(
        self, 
        word_freqs: Dict[Tuple[str, ...], int], 
        pair: Tuple[str, str]
    ) -> Dict[Tuple[str, ...], int]:
        """
        Merge all occurrences of a pair in the vocabulary.
        
        Example:
            word = ('r', 'e', 'v', 'e', 'n', 'u', 'e')
            pair = ('e', 'n')
            result = ('r', 'e', 'v', 'en', 'u', 'e')
        """
        new_word_freqs = {}
        
        for word, freq in word_freqs.items():
            new_word = []
            i = 0
            while i < len(word):
                # Check if current position matches the pair
                if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
                    new_word.append(word[i] + word[i + 1])
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word_freqs[tuple(new_word)] = freq
            
        return new_word_freqs
    
    def train(self, texts: List[str], verbose: bool = True) -> None:
        """
        Train BPE on a corpus of financial texts.
        
        Steps:
        1. Pre-tokenize (split into words)
        2. Convert words to character tuples
        3. Iteratively merge most frequent pairs
        4. Build final vocabulary
        """
        if verbose:
            print("Step 1: Pre-tokenizing corpus...")
        
        # Count word frequencies
        word_freqs = defaultdict(int)
        for text in texts:
            # Pre-tokenize
            words = self.pattern.findall(text.lower())
            for word in words:
                # Convert to character tuple
                word_freqs[tuple(word)] += 1
        
        if verbose:
            print(f"   Found {len(word_freqs)} unique words")
        
        # Initialize vocab with characters
        chars = set()
        for word in word_freqs.keys():
            chars.update(word)
        
        # Start vocab with special tokens + characters
        self.vocab = dict(self.special_tokens)
        for char in sorted(chars):
            if char not in self.vocab:
                self.vocab[char] = len(self.vocab)
        
        initial_vocab_size = len(self.vocab)
        num_merges = self.vocab_size - initial_vocab_size
        
        if verbose:
            print(f"Step 2: Learning {num_merges} merges...")
        
        # BPE training loop
        for i in range(num_merges):
            # Get pair frequencies
            pairs = self._get_stats(word_freqs)
            if not pairs:
                break
            
            # Find most frequent pair
            best_pair = max(pairs, key=pairs.get)
            
            # Merge it
            word_freqs = self._merge_pair(word_freqs, best_pair)
            
            # Add to merges and vocab
            self.merges.append(best_pair)
            new_token = best_pair[0] + best_pair[1]
            self.vocab[new_token] = len(self.vocab)
            
            if verbose and (i + 1) % 500 == 0:
                print(f"   Merge {i + 1}/{num_merges}: '{best_pair[0]}' + '{best_pair[1]}' -> '{new_token}' (freq: {pairs[best_pair]})")
        
        # Build inverse vocab
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        
        if verbose:
            print(f"Step 3: Final vocab size: {len(self.vocab)}")
            self._print_interesting_tokens()
    
    def _print_interesting_tokens(self) -> None:
        """Show finance-relevant tokens learned."""
        finance_keywords = ['revenue', 'profit', 'loss', 'stock', 'share', 'dividend',
                          'earnings', 'quarter', 'annual', 'growth', 'market', 'invest']
        
        print("\n   Finance-relevant tokens learned:")
        for token in sorted(self.vocab.keys(), key=len, reverse=True)[:50]:
            for keyword in finance_keywords:
                if token in keyword or keyword in token:
                    print(f"      '{token}' (id: {self.vocab[token]})")
                    break
    
    def encode(self, text: str) -> List[int]:
        """
        Encode text to token IDs.
        
        Process:
        1. Pre-tokenize into words
        2. Split each word into characters
        3. Apply learned merges in order
        4. Convert tokens to IDs
        """
        tokens = []
        words = self.pattern.findall(text.lower())
        
        for word in words:
            # Start with characters
            word_tokens = list(word)
            
            # Apply merges in order
            for merge in self.merges:
                i = 0
                while i < len(word_tokens) - 1:
                    if (word_tokens[i], word_tokens[i + 1]) == merge:
                        word_tokens = word_tokens[:i] + [word_tokens[i] + word_tokens[i + 1]] + word_tokens[i + 2:]
                    else:
                        i += 1
            
            # Convert to IDs
            for token in word_tokens:
                if token in self.vocab:
                    tokens.append(self.vocab[token])
                else:
                    tokens.append(self.vocab["<UNK>"])
        
        return tokens
    
    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs back to text."""
        tokens = []
        for id in token_ids:
            if id in self.inverse_vocab:
                token = self.inverse_vocab[id]
                if token not in self.special_tokens:
                    tokens.append(token)
        return "".join(tokens)
    
    def save(self, path: str) -> None:
        """Save tokenizer to disk."""
        data = {
            "vocab": self.vocab,
            "merges": self.merges,
            "vocab_size": self.vocab_size
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Saved tokenizer to {path}")
    
    def load(self, path: str) -> None:
        """Load tokenizer from disk."""
        with open(path, 'r') as f:
            data = json.load(f)
        self.vocab = data["vocab"]
        self.merges = [tuple(m) for m in data["merges"]]
        self.vocab_size = data.get("vocab_size", len(data["vocab"]))
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        print(f"Loaded tokenizer with vocab size {len(self.vocab)}")


# Quick test
if __name__ == "__main__":
    # Sample financial text for testing
    sample_texts = [
        "Apple reported quarterly revenue of $89.5 billion, up 8% year over year.",
        "The company's earnings per share exceeded analyst expectations.",
        "Revenue growth was driven by strong iPhone sales in emerging markets.",
        "Operating margin improved to 29.8% compared to 27.3% last quarter.",
        "The board declared a quarterly dividend of $0.24 per share.",
        "Management expects continued revenue growth in the next fiscal year.",
        "The stock price increased 5% following the earnings announcement.",
        "Analysts upgraded their price target citing strong fundamentals.",
    ] * 100  # Repeat to simulate larger corpus
    
    print("=" * 60)
    print("BPE TOKENIZER TRAINING DEMO")
    print("=" * 60)
    
    # Train tokenizer
    tokenizer = BPETokenizer(vocab_size=500)  # Small for demo
    tokenizer.train(sample_texts)
    
    # Test encoding/decoding
    print("\n" + "=" * 60)
    print("ENCODING TEST")
    print("=" * 60)
    
    test_text = "Apple's quarterly revenue increased by 12%."
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)
    
    print(f"\nOriginal:  {test_text}")
    print(f"Token IDs: {encoded}")
    print(f"Decoded:   {decoded}")
    print(f"Tokens:    {[tokenizer.inverse_vocab[id] for id in encoded]}")
