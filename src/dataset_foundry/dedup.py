"""Exact and near-duplicate detection for document collections."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from dataset_foundry.hashing import (
    LSHIndex,
    MinHasher,
    SimHashIndex,
    UnionFind,
    exact_content_hash,
    minhash_jaccard,
    simhash,
)
from dataset_foundry.models import Document, DropEvent


@dataclass(slots=True)
class DedupConfig:
    """Configuration for exact, MinHash+LSH, and SimHash deduplication."""

    exact: bool = True
    minhash: bool = True
    simhash: bool = True
    shingle_size: int = 3
    shingle_mode: str = "word"
    num_perm: int = 128
    lsh_bands: int = 16
    jaccard_threshold: float = 0.8
    minhash_seed: int = 1
    simhash_bits: int = 64
    simhash_ngram: int = 3
    simhash_mode: str = "word"
    hamming_threshold: int = 3


@dataclass(slots=True)
class DedupResult:
    kept: list[Document]
    dropped: list[DropEvent] = field(default_factory=list)
    clusters: list[list[str]] = field(default_factory=list)


def exact_deduplicate(documents: Sequence[Document]) -> DedupResult:
    """Drop documents whose normalized text hash was already seen."""
    seen: dict[str, str] = {}
    kept: list[Document] = []
    dropped: list[DropEvent] = []
    clusters: dict[str, list[str]] = {}
    for doc in documents:
        digest = exact_content_hash(doc.text)
        if digest in seen:
            dropped.append(
                DropEvent(
                    doc_id=doc.id,
                    reason="exact_duplicate",
                    detail=f"duplicate_of={seen[digest]}",
                )
            )
            clusters[digest].append(doc.id)
            continue
        seen[digest] = doc.id
        clusters[digest] = [doc.id]
        kept.append(doc)
    multi = [ids for ids in clusters.values() if len(ids) > 1]
    return DedupResult(kept=kept, dropped=dropped, clusters=multi)


def minhash_deduplicate(
    documents: Sequence[Document],
    config: DedupConfig | None = None,
) -> DedupResult:
    """Near-deduplicate with MinHash signatures and banded LSH candidate search."""
    cfg = config or DedupConfig()
    if not documents:
        return DedupResult(kept=[])

    hasher = MinHasher(num_perm=cfg.num_perm, seed=cfg.minhash_seed)
    index = LSHIndex(num_perm=cfg.num_perm, bands=cfg.lsh_bands)
    signatures: list[np.ndarray] = []
    union = UnionFind(len(documents))

    for i, doc in enumerate(documents):
        signature = hasher.signature(
            doc.text,
            shingle_size=cfg.shingle_size,
            shingle_mode=cfg.shingle_mode,
        )
        candidates = index.query(signature)
        for candidate in candidates:
            estimate = minhash_jaccard(signature, signatures[candidate])
            if estimate >= cfg.jaccard_threshold:
                union.union(i, candidate)
        index.insert(i, signature)
        signatures.append(signature)

    return _keep_cluster_representatives(
        documents,
        union,
        reason="minhash_near_duplicate",
    )


def simhash_deduplicate(
    documents: Sequence[Document],
    config: DedupConfig | None = None,
) -> DedupResult:
    """Near-deduplicate with SimHash fingerprints and Hamming-distance search."""
    cfg = config or DedupConfig()
    if not documents:
        return DedupResult(kept=[])

    index = SimHashIndex(bits=cfg.simhash_bits, threshold=cfg.hamming_threshold)
    union = UnionFind(len(documents))

    for i, doc in enumerate(documents):
        fingerprint = simhash(
            doc.text,
            bits=cfg.simhash_bits,
            ngram_size=cfg.simhash_ngram,
            mode=cfg.simhash_mode,
        )
        matches = index.query(fingerprint)
        for candidate, _distance in matches:
            union.union(i, candidate)
        index.insert(i, fingerprint)

    return _keep_cluster_representatives(
        documents,
        union,
        reason="simhash_near_duplicate",
    )


def deduplicate(
    documents: Sequence[Document],
    config: DedupConfig | None = None,
) -> DedupResult:
    """Run the configured exact and near-dedup stages in sequence."""
    cfg = config or DedupConfig()
    current = list(documents)
    dropped: list[DropEvent] = []
    clusters: list[list[str]] = []

    if cfg.exact:
        result = exact_deduplicate(current)
        current = result.kept
        dropped.extend(result.dropped)
        clusters.extend(result.clusters)
    if cfg.minhash:
        result = minhash_deduplicate(current, cfg)
        current = result.kept
        dropped.extend(result.dropped)
        clusters.extend(result.clusters)
    if cfg.simhash:
        result = simhash_deduplicate(current, cfg)
        current = result.kept
        dropped.extend(result.dropped)
        clusters.extend(result.clusters)
    return DedupResult(kept=current, dropped=dropped, clusters=clusters)


def _keep_cluster_representatives(
    documents: Sequence[Document],
    union: UnionFind,
    *,
    reason: str,
) -> DedupResult:
    clusters_by_root: dict[int, list[int]] = {}
    for i in range(len(documents)):
        root = union.find(i)
        clusters_by_root.setdefault(root, []).append(i)

    keep_indices: set[int] = set()
    dropped: list[DropEvent] = []
    clusters: list[list[str]] = []
    for members in clusters_by_root.values():
        members_sorted = sorted(members)
        representative = members_sorted[0]
        keep_indices.add(representative)
        if len(members_sorted) > 1:
            clusters.append([documents[i].id for i in members_sorted])
            for duplicate in members_sorted[1:]:
                dropped.append(
                    DropEvent(
                        doc_id=documents[duplicate].id,
                        reason=reason,
                        detail=f"duplicate_of={documents[representative].id}",
                    )
                )

    kept = [documents[i] for i in range(len(documents)) if i in keep_indices]
    return DedupResult(kept=kept, dropped=dropped, clusters=clusters)


def iter_kept_ids(result: DedupResult) -> Iterable[str]:
    for doc in result.kept:
        yield doc.id
