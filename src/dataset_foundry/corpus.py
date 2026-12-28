"""Deterministic realistic corpus generation for CPU benchmarks."""

from __future__ import annotations

import random

from dataset_foundry.models import Document

_SUBJECTS = [
    "survey team",
    "compiler engineer",
    "harbor pilot",
    "archive clerk",
    "clinic nurse",
    "orbital analyst",
    "forest ranger",
    "market inspector",
    "bridge designer",
    "weather observer",
    "museum curator",
    "rail dispatcher",
]
_VERBS = [
    "recorded",
    "compared",
    "revised",
    "measured",
    "catalogued",
    "inspected",
    "summarized",
    "verified",
    "mapped",
    "scheduled",
]
_OBJECTS = [
    "sediment layers",
    "instruction schedules",
    "tide tables",
    "handwritten letters",
    "vital signs",
    "telemetry frames",
    "canopy transects",
    "produce invoices",
    "load calculations",
    "pressure readings",
    "exhibition labels",
    "signal timings",
]
_PLACES = [
    "eastern bank",
    "release branch",
    "north quay",
    "reading room",
    "west wing",
    "night shift",
    "ridge trail",
    "central hall",
    "south span",
    "coastal station",
    "upper gallery",
    "yard office",
]
_DETAILS = [
    "The notes were stored with a checksum and a short abstract.",
    "A second reviewer confirmed the measurements the following morning.",
    "The appendix lists instrument identifiers and calibration dates.",
    "Operators kept a handwritten backup in case the feed dropped.",
    "The summary distinguishes confirmed findings from open questions.",
    "Each sample received a stable identifier before transport.",
    "The log includes weather, crew names, and instrument drift.",
    "Follow-up work is planned after the remaining gaps are closed.",
]

_PT_SENTENCES = [
    "A equipe de pesquisa atravessou o vale do rio e registrou camadas de sedimento.",
    "O compilador reescreveu a representação intermediária antes da alocação de registradores.",
    "Os agricultores armazenaram a colheita em armazéns sombreados e mediram a umidade.",
    "A biblioteca municipal digitalizou cartas manuscritas e publicou um catálogo pesquisável.",
    "A clínica marcou consultas de retorno e explicou o plano de tratamento em linguagem clara.",
]


def generate_corpus(
    n_docs: int = 2000,
    *,
    seed: int = 7,
    duplicate_rate: float = 0.08,
    near_duplicate_rate: float = 0.07,
    short_rate: float = 0.05,
    junk_rate: float = 0.04,
    contaminate_rate: float = 0.03,
    portuguese_rate: float = 0.06,
) -> list[Document]:
    """Generate a mixed corpus with unique docs, duplicates, junk, and leakage."""
    if n_docs < 0:
        raise ValueError("n_docs must be non-negative")
    rng = random.Random(seed)
    documents: list[Document] = []
    unique_pool: list[str] = []

    contaminating = (
        "Question: Which river is traditionally cited as the longest river "
        "in South America and drains a vast tropical rainforest basin?"
    )

    for i in range(n_docs):
        roll = rng.random()
        doc_id = f"gen-{i:06d}"
        if roll < short_rate:
            text = f"Too short {i}."
        elif roll < short_rate + junk_rate:
            text = f"!!! ### $$$ %%% *** {i} " * 12
        elif roll < short_rate + junk_rate + contaminate_rate:
            wrapper = _unique_document(rng, i)
            text = f"{wrapper} {contaminating} The surrounding notes remain unique to item {i}."
        elif roll < short_rate + junk_rate + contaminate_rate + portuguese_rate:
            base = rng.choice(_PT_SENTENCES)
            extra = rng.choice(_PT_SENTENCES)
            text = " ".join(
                [base, extra, f"Registro {i} foi arquivado após a revisão técnica."] * 2
            )
        elif roll < short_rate + junk_rate + contaminate_rate + portuguese_rate + duplicate_rate:
            if unique_pool:
                text = rng.choice(unique_pool)
            else:
                text = _unique_document(rng, i)
                unique_pool.append(text)
        elif (
            roll
            < short_rate
            + junk_rate
            + contaminate_rate
            + portuguese_rate
            + duplicate_rate
            + near_duplicate_rate
        ):
            if unique_pool:
                source = rng.choice(unique_pool)
                text = source + " The field notes were archived after the expedition."
            else:
                text = _unique_document(rng, i)
                unique_pool.append(text)
        else:
            text = _unique_document(rng, i)
            unique_pool.append(text)
        documents.append(Document(id=doc_id, text=text, metadata={"generated": True, "seed": seed}))
    return documents


def _unique_document(rng: random.Random, index: int) -> str:
    sentences = []
    n_sentences = rng.randint(5, 9)
    for step in range(n_sentences):
        subject = rng.choice(_SUBJECTS)
        verb = rng.choice(_VERBS)
        obj = rng.choice(_OBJECTS)
        place = rng.choice(_PLACES)
        detail = rng.choice(_DETAILS)
        sentences.append(
            f"During pass {step + 1} the {subject} {verb} {obj} near the {place}. {detail}"
        )
    batch = rng.randint(1000, 9999)
    week = rng.randint(1, 52)
    sentences.append(f"Document {index} closes with batch {batch} and week {week}.")
    return " ".join(sentences)
