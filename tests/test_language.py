"""Language identification tests for supported languages and code."""

from __future__ import annotations

from dataset_foundry.language import (
    LanguageFilterConfig,
    apply_language_filter,
    code_score,
    identify_language,
)
from dataset_foundry.models import Document

SAMPLES = {
    "en": (
        "The committee published a detailed report about the new training corpus and "
        "the researchers compared several filtering strategies during the evaluation."
    ),
    "pt": (
        "O comitê publicou um relatório detalhado sobre o novo corpus de treinamento e "
        "os pesquisadores compararam várias estratégias de filtragem durante a avaliação."
    ),
    "es": (
        "El comité publicó un informe detallado sobre el nuevo corpus de entrenamiento y "
        "los investigadores compararon varias estrategias de filtrado durante la evaluación."
    ),
    "fr": (
        "Le comité a publié un rapport détaillé sur le nouveau corpus d'entraînement et "
        "les chercheurs ont comparé plusieurs stratégies de filtrage pendant l'évaluation."
    ),
    "de": (
        "Der Ausschuss veröffentlichte einen ausführlichen Bericht über den neuen "
        "Trainingskorpus und die Forscher verglichen mehrere Filterstrategien "
        "während der Bewertung."
    ),
}

CODE = """
import os
from pathlib import Path

def pack_sequences(documents, max_seq_len):
    bins = []
    for doc in documents:
        tokens = doc.text.split()
        if len(tokens) <= max_seq_len:
            bins.append(tokens)
    return bins

class Packer:
    def __init__(self, max_seq_len):
        self.max_seq_len = max_seq_len
"""


def test_identify_supported_languages() -> None:
    for lang, text in SAMPLES.items():
        guess = identify_language(text)
        assert guess.language == lang, (lang, guess.language, guess.scores)
        assert guess.confidence > 0.1


def test_portuguese_unicode_accents(portuguese_text: str) -> None:
    guess = identify_language(portuguese_text)
    assert guess.language == "pt"


def test_code_detection() -> None:
    assert code_score(CODE) >= 0.55
    guess = identify_language(CODE)
    assert guess.language == "code"


def test_language_filter_allowed_list() -> None:
    docs = [
        Document(id="en", text=SAMPLES["en"]),
        Document(id="pt", text=SAMPLES["pt"]),
        Document(id="code", text=CODE),
    ]
    result = apply_language_filter(
        docs,
        LanguageFilterConfig(allowed_languages=("en",), min_confidence=0.1),
    )
    assert [doc.id for doc in result.kept] == ["en"]
    reasons = {event.reason for event in result.dropped}
    assert "language_not_allowed" in reasons


def test_language_filter_allows_portuguese_when_configured() -> None:
    docs = [Document(id="pt", text=SAMPLES["pt"])]
    result = apply_language_filter(
        docs,
        LanguageFilterConfig(allowed_languages=("en", "pt"), min_confidence=0.1),
    )
    assert len(result.kept) == 1
    assert result.kept[0].metadata["language"] == "pt"


def test_empty_text_is_unknown() -> None:
    guess = identify_language("")
    assert guess.language == "unknown"
