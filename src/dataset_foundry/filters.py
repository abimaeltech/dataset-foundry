"""Length and quality heuristic filters for training documents."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from dataset_foundry.models import Document, DropEvent
from dataset_foundry.textutil import (
    alphanumeric_ratio,
    line_count,
    symbol_count,
    tokenize_words,
    uppercase_ratio,
)

_BOILERPLATE_PHRASES = (
    "all rights reserved",
    "cookie policy",
    "privacy policy",
    "terms of service",
    "terms of use",
    "click here",
    "subscribe to our newsletter",
    "lorem ipsum",
    "javascript is disabled",
    "enable cookies",
    "copyright ©",
    "copyright (c)",
)


@dataclass(slots=True)
class LengthFilterConfig:
    min_chars: int | None = 32
    max_chars: int | None = 100_000
    min_words: int | None = 8
    max_words: int | None = 100_000
    min_lines: int | None = 1
    max_lines: int | None = 10_000


@dataclass(slots=True)
class QualityFilterConfig:
    max_symbol_to_word_ratio: float | None = 0.35
    max_uppercase_ratio: float | None = 0.45
    max_duplicate_line_ratio: float | None = 0.40
    max_ellipsis_ratio: float | None = 0.15
    max_boilerplate_ratio: float | None = 0.20
    min_alphanumeric_ratio: float | None = 0.55
    min_avg_word_length: float | None = 2.0
    max_avg_word_length: float | None = 18.0


@dataclass(slots=True)
class QualityScores:
    chars: int
    words: int
    lines: int
    symbol_to_word_ratio: float
    uppercase_ratio: float
    duplicate_line_ratio: float
    ellipsis_ratio: float
    boilerplate_ratio: float
    alphanumeric_ratio: float
    avg_word_length: float


@dataclass(slots=True)
class FilterResult:
    kept: list[Document]
    dropped: list[DropEvent]


def compute_quality_scores(text: str) -> QualityScores:
    """Compute deterministic quality heuristics for a document."""
    words = tokenize_words(text, lowercase=False)
    word_count = len(words)
    chars = len(text)
    lines = [line for line in text.splitlines() if line.strip()]
    n_lines = len(lines) if lines else line_count(text)

    symbols = symbol_count(text)
    symbol_to_word = (symbols / word_count) if word_count else float(symbols)

    if lines:
        counts = Counter(line.strip() for line in lines)
        duplicate_lines = sum(count - 1 for count in counts.values() if count > 1)
        duplicate_line_ratio = duplicate_lines / len(lines)
    else:
        duplicate_line_ratio = 0.0

    ellipsis_hits = text.count("...") + text.count("…")
    ellipsis_ratio = (ellipsis_hits / max(n_lines, 1)) if text else 0.0

    lowered = text.casefold()
    boilerplate_hits = sum(1 for phrase in _BOILERPLATE_PHRASES if phrase in lowered)
    boilerplate_ratio = boilerplate_hits / max(len(_BOILERPLATE_PHRASES), 1)

    avg_word_length = (sum(len(word) for word in words) / word_count) if word_count else 0.0

    return QualityScores(
        chars=chars,
        words=word_count,
        lines=n_lines,
        symbol_to_word_ratio=symbol_to_word,
        uppercase_ratio=uppercase_ratio(text),
        duplicate_line_ratio=duplicate_line_ratio,
        ellipsis_ratio=ellipsis_ratio,
        boilerplate_ratio=boilerplate_ratio,
        alphanumeric_ratio=alphanumeric_ratio(text),
        avg_word_length=avg_word_length,
    )


def length_filter_reason(text: str, config: LengthFilterConfig) -> str | None:
    scores_chars = len(text)
    words = len(tokenize_words(text, lowercase=False))
    lines = line_count(text)
    if config.min_chars is not None and scores_chars < config.min_chars:
        return "too_short_chars"
    if config.max_chars is not None and scores_chars > config.max_chars:
        return "too_long_chars"
    if config.min_words is not None and words < config.min_words:
        return "too_short_words"
    if config.max_words is not None and words > config.max_words:
        return "too_long_words"
    if config.min_lines is not None and lines < config.min_lines:
        return "too_few_lines"
    if config.max_lines is not None and lines > config.max_lines:
        return "too_many_lines"
    return None


def quality_filter_reason(text: str, config: QualityFilterConfig) -> str | None:
    scores = compute_quality_scores(text)
    checks: list[tuple[bool, str]] = [
        (
            config.max_symbol_to_word_ratio is not None
            and scores.symbol_to_word_ratio > config.max_symbol_to_word_ratio,
            "quality_symbol_ratio",
        ),
        (
            config.max_uppercase_ratio is not None
            and scores.uppercase_ratio > config.max_uppercase_ratio,
            "quality_uppercase_ratio",
        ),
        (
            config.max_duplicate_line_ratio is not None
            and scores.duplicate_line_ratio > config.max_duplicate_line_ratio,
            "quality_duplicate_lines",
        ),
        (
            config.max_ellipsis_ratio is not None
            and scores.ellipsis_ratio > config.max_ellipsis_ratio,
            "quality_ellipsis_ratio",
        ),
        (
            config.max_boilerplate_ratio is not None
            and scores.boilerplate_ratio > config.max_boilerplate_ratio,
            "quality_boilerplate_ratio",
        ),
        (
            config.min_alphanumeric_ratio is not None
            and scores.alphanumeric_ratio < config.min_alphanumeric_ratio,
            "quality_alphanumeric_ratio",
        ),
        (
            config.min_avg_word_length is not None
            and scores.avg_word_length < config.min_avg_word_length,
            "quality_avg_word_length_low",
        ),
        (
            config.max_avg_word_length is not None
            and scores.avg_word_length > config.max_avg_word_length,
            "quality_avg_word_length_high",
        ),
    ]
    for failed, reason in checks:
        if failed:
            return reason
    return None


def apply_length_filter(
    documents: Sequence[Document],
    config: LengthFilterConfig | None = None,
) -> FilterResult:
    cfg = config or LengthFilterConfig()
    kept: list[Document] = []
    dropped: list[DropEvent] = []
    for doc in documents:
        reason = length_filter_reason(doc.text, cfg)
        if reason is None:
            kept.append(doc)
        else:
            dropped.append(DropEvent(doc_id=doc.id, reason=reason))
    return FilterResult(kept=kept, dropped=dropped)


def apply_quality_filter(
    documents: Sequence[Document],
    config: QualityFilterConfig | None = None,
) -> FilterResult:
    cfg = config or QualityFilterConfig()
    kept: list[Document] = []
    dropped: list[DropEvent] = []
    for doc in documents:
        reason = quality_filter_reason(doc.text, cfg)
        if reason is None:
            kept.append(doc)
        else:
            dropped.append(DropEvent(doc_id=doc.id, reason=reason))
    return FilterResult(kept=kept, dropped=dropped)


def apply_filters(
    documents: Sequence[Document],
    *,
    length: LengthFilterConfig | None = None,
    quality: QualityFilterConfig | None = None,
) -> FilterResult:
    length_result = apply_length_filter(documents, length)
    quality_result = apply_quality_filter(length_result.kept, quality)
    return FilterResult(
        kept=quality_result.kept,
        dropped=[*length_result.dropped, *quality_result.dropped],
    )
