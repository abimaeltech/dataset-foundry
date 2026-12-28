"""Text normalization, tokenization, n-grams, and token estimation."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence

_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)
_NON_ALNUM_RE = re.compile(r"[^\w\s]", re.UNICODE)

Tokenizer = Callable[[str], Sequence[int] | Sequence[str] | int]


def normalize_text(text: str, *, lowercase: bool = True, collapse_ws: bool = True) -> str:
    """NFKC-normalize text, optionally lowercasing and collapsing whitespace."""
    normalized = unicodedata.normalize("NFKC", text)
    if lowercase:
        normalized = normalized.casefold()
    if collapse_ws:
        normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def tokenize_words(text: str, *, lowercase: bool = True) -> list[str]:
    """Split text into Unicode word tokens."""
    source = normalize_text(text, lowercase=lowercase, collapse_ws=True)
    return _WORD_RE.findall(source)


def word_ngrams(tokens: Sequence[str], n: int) -> list[tuple[str, ...]]:
    """Return overlapping word n-grams. Empty when the token list is shorter than n."""
    if n <= 0:
        raise ValueError("n-gram size must be positive")
    if len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def char_ngrams(text: str, n: int, *, pad: bool = True) -> list[str]:
    """Return character n-grams over normalized text."""
    if n <= 0:
        raise ValueError("n-gram size must be positive")
    source = normalize_text(text)
    if pad:
        source = f"{' ' * (n - 1)}{source}{' ' * (n - 1)}"
    if len(source) < n:
        return [source] if source else []
    return [source[i : i + n] for i in range(len(source) - n + 1)]


def shingles(
    text: str,
    size: int,
    *,
    mode: str = "word",
) -> set[str]:
    """Build a shingle set for MinHash / Jaccard comparisons."""
    if size <= 0:
        raise ValueError("shingle size must be positive")
    if mode == "word":
        tokens = tokenize_words(text)
        grams = word_ngrams(tokens, size)
        if not grams and tokens:
            return {" ".join(tokens)}
        return {" ".join(gram) for gram in grams}
    if mode == "char":
        grams = char_ngrams(text, size, pad=False)
        if not grams:
            normalized = normalize_text(text)
            return {normalized} if normalized else set()
        return set(grams)
    raise ValueError(f"unknown shingle mode: {mode}")


def jaccard(a: set[str], b: set[str]) -> float:
    """Exact Jaccard similarity of two sets."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union if union else 0.0


def containment(query: set[str], reference: set[str]) -> float:
    """Fraction of query items that appear in the reference set."""
    if not query:
        return 0.0
    return len(query & reference) / len(query)


def whitespace_token_count(text: str) -> int:
    """Whitespace token estimator used when no tokenizer is supplied."""
    stripped = text.strip()
    if not stripped:
        return 0
    return len(stripped.split())


def estimate_tokens(text: str, tokenizer: Tokenizer | None = None) -> int:
    """Estimate token count with a pluggable tokenizer or whitespace fallback.

    The tokenizer may return:
    - an integer token count
    - a sequence of token ids or token strings
    """
    if tokenizer is None:
        return whitespace_token_count(text)
    encoded = tokenizer(text)
    if isinstance(encoded, int):
        return max(0, encoded)
    return len(encoded)


def line_count(text: str) -> int:
    if text == "":
        return 0
    return text.count("\n") + 1


def alphanumeric_ratio(text: str) -> float:
    if not text:
        return 0.0
    alnum = sum(1 for ch in text if ch.isalnum())
    return alnum / len(text)


def uppercase_ratio(text: str, *, letters_only: bool = True) -> float:
    letters = [ch for ch in text if ch.isalpha()] if letters_only else list(text)
    if not letters:
        return 0.0
    upper = sum(1 for ch in letters if ch.isupper())
    return upper / len(letters)


def symbol_count(text: str) -> int:
    return len(_NON_ALNUM_RE.findall(text))


def iter_nonempty(items: Iterable[str]) -> Iterable[str]:
    for item in items:
        if item and item.strip():
            yield item
