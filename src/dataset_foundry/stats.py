"""Corpus statistics used by the CLI `stats` command and pipeline audits."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from dataset_foundry.filters import compute_quality_scores
from dataset_foundry.language import identify_language
from dataset_foundry.models import Document
from dataset_foundry.textutil import estimate_tokens, tokenize_words


def corpus_stats(documents: Sequence[Document]) -> dict[str, Any]:
    if not documents:
        return {
            "documents": 0,
            "characters": 0,
            "words": 0,
            "tokens": 0,
            "languages": {},
            "avg_chars": 0.0,
            "avg_words": 0.0,
            "avg_tokens": 0.0,
        }

    languages: Counter[str] = Counter()
    chars = 0
    words = 0
    tokens = 0
    quality_accum = {
        "symbol_to_word_ratio": 0.0,
        "uppercase_ratio": 0.0,
        "duplicate_line_ratio": 0.0,
        "alphanumeric_ratio": 0.0,
        "avg_word_length": 0.0,
    }
    for doc in documents:
        chars += len(doc.text)
        word_tokens = tokenize_words(doc.text, lowercase=False)
        words += len(word_tokens)
        tokens += estimate_tokens(doc.text)
        guess = identify_language(doc.text)
        languages[guess.language] += 1
        scores = compute_quality_scores(doc.text)
        quality_accum["symbol_to_word_ratio"] += scores.symbol_to_word_ratio
        quality_accum["uppercase_ratio"] += scores.uppercase_ratio
        quality_accum["duplicate_line_ratio"] += scores.duplicate_line_ratio
        quality_accum["alphanumeric_ratio"] += scores.alphanumeric_ratio
        quality_accum["avg_word_length"] += scores.avg_word_length

    n = len(documents)
    return {
        "documents": n,
        "characters": chars,
        "words": words,
        "tokens": tokens,
        "languages": dict(languages),
        "avg_chars": chars / n,
        "avg_words": words / n,
        "avg_tokens": tokens / n,
        "avg_quality": {key: value / n for key, value in quality_accum.items()},
    }
