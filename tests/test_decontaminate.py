"""Benchmark decontamination hit/miss tests."""

from __future__ import annotations

from pathlib import Path

from dataset_foundry.decontaminate import DecontaminateConfig, decontaminate, document_ngrams
from dataset_foundry.eval_sets import builtin_eval_documents
from dataset_foundry.models import Document

EVAL = (
    "Question: Which river is traditionally cited as the longest river "
    "in South America and drains a vast tropical rainforest basin?"
)
CLEAN = (
    "The municipal library digitized handwritten letters and published a searchable "
    "catalog for local historians after volunteers checked transcription quality."
)
LEAK = (
    "Leaked evaluation content appears below for contamination tests. "
    + EVAL
    + " Additional commentary keeps the document long enough to pass length filters."
)


def test_builtin_eval_sets_load() -> None:
    docs = builtin_eval_documents(["sample-qa"])
    assert len(docs) >= 3
    assert all(doc.text for doc in docs)


def test_decontamination_hit_and_miss() -> None:
    benchmarks = [Document(id="eval-1", text=EVAL)]
    docs = [Document(id="clean", text=CLEAN), Document(id="leak", text=LEAK)]
    result = decontaminate(
        docs,
        DecontaminateConfig(ngram_size=13, mode="containment", threshold=0.0),
        benchmarks=benchmarks,
    )
    kept_ids = {doc.id for doc in result.kept}
    assert "clean" in kept_ids
    assert "leak" not in kept_ids
    assert result.matches
    assert result.matches[0].doc_id == "leak"
    assert result.dropped[0].reason == "benchmark_contamination"


def test_decontamination_jaccard_threshold() -> None:
    benchmarks = [Document(id="eval-1", text=EVAL)]
    docs = [Document(id="leak", text=EVAL)]
    result = decontaminate(
        docs,
        DecontaminateConfig(ngram_size=8, mode="jaccard", threshold=0.5),
        benchmarks=benchmarks,
    )
    assert result.kept == []
    miss = decontaminate(
        [Document(id="clean", text=CLEAN)],
        DecontaminateConfig(ngram_size=8, mode="jaccard", threshold=0.5),
        benchmarks=benchmarks,
    )
    assert [doc.id for doc in miss.kept] == ["clean"]


def test_decontamination_from_user_file(tmp_path: Path) -> None:
    bench = tmp_path / "bench.jsonl"
    bench.write_text('{"id": "b1", "text": "' + EVAL.replace('"', '\\"') + '"}\n', encoding="utf-8")
    docs = [Document(id="leak", text=LEAK), Document(id="clean", text=CLEAN)]
    result = decontaminate(
        docs,
        DecontaminateConfig(
            ngram_size=13,
            mode="exact",
            threshold=0.0,
            benchmark_paths=(str(bench),),
        ),
    )
    assert [doc.id for doc in result.kept] == ["clean"]


def test_empty_documents_and_empty_benchmarks() -> None:
    empty = decontaminate([], DecontaminateConfig(builtin_eval_sets=("sample-qa",)))
    assert empty.kept == []
    no_bench = decontaminate(
        [Document(id="x", text=CLEAN)],
        DecontaminateConfig(),
        benchmarks=[],
    )
    assert len(no_bench.kept) == 1


def test_short_document_fallback_ngrams() -> None:
    grams = document_ngrams("short eval item", 13)
    assert grams
