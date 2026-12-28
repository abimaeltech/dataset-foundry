"""Length and quality filter tests, including unicode Portuguese text."""

from __future__ import annotations

from dataset_foundry.filters import (
    LengthFilterConfig,
    QualityFilterConfig,
    apply_length_filter,
    apply_quality_filter,
    compute_quality_scores,
    length_filter_reason,
    quality_filter_reason,
)
from dataset_foundry.models import Document

GOOD = (
    "The clinic scheduled follow-up visits and explained the treatment plan in plain language. "
    "Nurses recorded vital signs at each appointment and shared printed summaries with patients."
)


def test_length_filter_empty_and_short() -> None:
    cfg = LengthFilterConfig(min_chars=20, min_words=5, min_lines=1)
    assert length_filter_reason("", cfg) == "too_short_chars"
    assert length_filter_reason("Too short.", cfg) == "too_short_chars"
    docs = [Document(id="s", text="Too short."), Document(id="g", text=GOOD)]
    result = apply_length_filter(docs, cfg)
    assert [doc.id for doc in result.kept] == ["g"]
    assert result.dropped[0].reason == "too_short_chars"


def test_length_filter_max_bounds() -> None:
    cfg = LengthFilterConfig(min_chars=1, min_words=1, max_chars=40, max_words=8, max_lines=2)
    long_text = "word " * 20
    assert length_filter_reason(long_text, cfg) in {"too_long_chars", "too_long_words"}
    many_lines = "alpha beta gamma\n" * 5
    cfg2 = LengthFilterConfig(
        min_chars=1, min_words=1, max_lines=2, max_chars=10_000, max_words=100
    )
    assert length_filter_reason(many_lines, cfg2) == "too_many_lines"


def test_quality_scores_on_portuguese(portuguese_text: str) -> None:
    scores = compute_quality_scores(portuguese_text)
    assert scores.words >= 8
    assert scores.alphanumeric_ratio > 0.7
    assert scores.avg_word_length > 2.0
    assert quality_filter_reason(portuguese_text, QualityFilterConfig()) is None


def test_quality_rejects_symbol_junk() -> None:
    junk = "!!! ### $$$ %%% *** " * 12
    reason = quality_filter_reason(junk, QualityFilterConfig())
    assert reason in {
        "quality_symbol_ratio",
        "quality_alphanumeric_ratio",
        "quality_avg_word_length_low",
    }


def test_quality_rejects_uppercase_shouting() -> None:
    shout = "THIS DOCUMENT IS WRITTEN ENTIRELY IN UPPERCASE LETTERS FOR TESTING FILTERS NOW"
    reason = quality_filter_reason(shout, QualityFilterConfig(max_uppercase_ratio=0.4))
    assert reason == "quality_uppercase_ratio"


def test_quality_duplicate_line_ratio() -> None:
    text = "repeated boilerplate line for the corpus\n" * 8
    scores = compute_quality_scores(text)
    assert scores.duplicate_line_ratio > 0.5
    result = apply_quality_filter(
        [Document(id="d", text=text)],
        QualityFilterConfig(max_duplicate_line_ratio=0.3, min_alphanumeric_ratio=0.1),
    )
    assert result.kept == []
    assert result.dropped[0].reason == "quality_duplicate_lines"


def test_quality_boilerplate_and_ellipsis() -> None:
    text = (
        "All rights reserved. Cookie policy. Privacy policy. Terms of service. "
        "Click here... Click here... Click here... Subscribe to our newsletter..."
    )
    scores = compute_quality_scores(text)
    assert scores.boilerplate_ratio > 0.0
    assert scores.ellipsis_ratio > 0.0
