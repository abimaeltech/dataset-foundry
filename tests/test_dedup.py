"""Behavioral tests for exact, MinHash, and SimHash deduplication."""

from __future__ import annotations

from dataset_foundry.dedup import (
    DedupConfig,
    deduplicate,
    exact_deduplicate,
    minhash_deduplicate,
    simhash_deduplicate,
)
from dataset_foundry.models import Document


def _doc(doc_id: str, text: str) -> Document:
    return Document(id=doc_id, text=text)


BASE = (
    "The survey team followed the river valley for three days and recorded "
    "sediment layers along the eastern bank. Field notes describe gravel bars, "
    "seasonal flooding, and the location of a collapsed footbridge near the village."
)
NEAR = BASE + " The notes were archived after the expedition returned."
FAR = (
    "Mission planners adjusted the orbital insertion burn after reviewing telemetry "
    "from the probe. The navigation team updated the predicted trajectory overnight."
)
PT = (
    "A equipe de pesquisa atravessou o vale do rio durante três dias e registrou "
    "camadas de sedimento na margem leste da planície inundável."
)


def test_exact_dedup_empty() -> None:
    result = exact_deduplicate([])
    assert result.kept == []
    assert result.dropped == []


def test_exact_dedup_normalized_duplicates() -> None:
    docs = [
        _doc("1", "Hello   WORLD from the curation pipeline today"),
        _doc("2", "hello world from the curation pipeline today"),
        _doc("3", "A completely different sentence about orbital mechanics and telemetry."),
    ]
    result = exact_deduplicate(docs)
    assert [doc.id for doc in result.kept] == ["1", "3"]
    assert result.dropped[0].reason == "exact_duplicate"
    assert result.dropped[0].doc_id == "2"


def test_exact_dedup_unicode_portuguese() -> None:
    docs = [_doc("p1", PT), _doc("p2", PT), _doc("p3", PT + " Extra.")]
    result = exact_deduplicate(docs)
    assert [doc.id for doc in result.kept] == ["p1", "p3"]


def test_minhash_drops_near_duplicates_and_keeps_distant() -> None:
    docs = [_doc("base", BASE), _doc("near", NEAR), _doc("far", FAR)]
    result = minhash_deduplicate(
        docs,
        DedupConfig(jaccard_threshold=0.7, num_perm=128, lsh_bands=16, shingle_size=3),
    )
    kept_ids = {doc.id for doc in result.kept}
    assert "base" in kept_ids
    assert "far" in kept_ids
    assert "near" not in kept_ids
    assert any(event.reason == "minhash_near_duplicate" for event in result.dropped)


def test_minhash_precision_does_not_merge_unrelated_docs() -> None:
    docs = [
        _doc("river", BASE),
        _doc("orbit", FAR),
        _doc(
            "harvest",
            "Farmers stored the harvest in shaded warehouses and measured moisture every morning. "
            "Cooperative managers compared the readings with last season before shipment.",
        ),
    ]
    result = minhash_deduplicate(docs, DedupConfig(jaccard_threshold=0.8))
    assert len(result.kept) == 3
    assert result.dropped == []


def test_simhash_drops_near_duplicates() -> None:
    # A one-token edit stays within a small Hamming radius; unrelated text does not.
    near = BASE.replace("village.", "village")
    docs = [_doc("base", BASE), _doc("near", near), _doc("far", FAR)]
    result = simhash_deduplicate(docs, DedupConfig(hamming_threshold=3, simhash_ngram=3))
    kept_ids = {doc.id for doc in result.kept}
    assert "base" in kept_ids
    assert "far" in kept_ids
    assert "near" not in kept_ids
    assert any(event.reason == "simhash_near_duplicate" for event in result.dropped)


def test_full_dedup_pipeline_order() -> None:
    docs = [
        _doc("1", BASE),
        _doc("2", BASE),
        _doc("3", NEAR),
        _doc("4", FAR),
    ]
    result = deduplicate(docs, DedupConfig(jaccard_threshold=0.7, hamming_threshold=8))
    kept_ids = [doc.id for doc in result.kept]
    assert "1" in kept_ids
    assert "2" not in kept_ids
    assert "4" in kept_ids
    reasons = {event.reason for event in result.dropped}
    assert "exact_duplicate" in reasons


def test_minhash_recall_on_paraphrase_cluster() -> None:
    cluster = [
        _doc(
            f"c{i}",
            BASE.replace("three days", "three days") + (" Additional note." * i),
        )
        for i in range(4)
    ]
    # Stronger near-duplicates: tiny suffix edits.
    cluster = [
        _doc("c0", BASE),
        _doc("c1", BASE + " Noted."),
        _doc("c2", BASE + " Noted again."),
        _doc("c3", FAR),
    ]
    result = minhash_deduplicate(cluster, DedupConfig(jaccard_threshold=0.75))
    kept_ids = {doc.id for doc in result.kept}
    assert "c0" in kept_ids
    assert "c3" in kept_ids
    # At least the closest variants should collapse.
    assert len(kept_ids) < 4
