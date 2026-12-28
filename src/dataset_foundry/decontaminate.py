"""N-gram overlap decontamination against benchmark / evaluation sets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from dataset_foundry.eval_sets import builtin_eval_documents
from dataset_foundry.io import read_documents
from dataset_foundry.models import ContaminationMatch, Document, DropEvent
from dataset_foundry.textutil import tokenize_words, word_ngrams


@dataclass(slots=True)
class DecontaminateConfig:
    ngram_size: int = 13
    mode: str = "containment"  # exact | jaccard | containment
    threshold: float = 0.0
    benchmark_paths: tuple[str, ...] = ()
    builtin_eval_sets: tuple[str, ...] = ()
    drop_contaminated: bool = True


@dataclass(slots=True)
class DecontaminateResult:
    kept: list[Document]
    dropped: list[DropEvent]
    matches: list[ContaminationMatch] = field(default_factory=list)


def document_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    tokens = tokenize_words(text)
    grams = word_ngrams(tokens, n)
    if grams:
        return set(grams)
    # Short documents cannot form k-grams; fall back to the available token tuple
    # so exact short-eval leakage can still be detected.
    if tokens:
        return {tuple(tokens)}
    return set()


def load_benchmarks(config: DecontaminateConfig) -> list[Document]:
    benchmarks: list[Document] = []
    for path in config.benchmark_paths:
        benchmarks.extend(read_documents(path))
    if config.builtin_eval_sets:
        benchmarks.extend(builtin_eval_documents(list(config.builtin_eval_sets)))
    return benchmarks


class NgramDecontaminator:
    """Index benchmark n-grams and score training documents against them."""

    def __init__(self, benchmarks: Sequence[Document], ngram_size: int = 13) -> None:
        if ngram_size <= 0:
            raise ValueError("ngram_size must be positive")
        self.ngram_size = ngram_size
        self.benchmarks = list(benchmarks)
        self._benchmark_ngrams: list[set[tuple[str, ...]]] = [
            document_ngrams(doc.text, ngram_size) for doc in self.benchmarks
        ]
        self._inverted: dict[tuple[str, ...], list[int]] = {}
        for index, grams in enumerate(self._benchmark_ngrams):
            for gram in grams:
                self._inverted.setdefault(gram, []).append(index)

    def evaluate(
        self,
        document: Document,
        *,
        mode: str,
        threshold: float,
    ) -> ContaminationMatch | None:
        grams = document_ngrams(document.text, self.ngram_size)
        if not grams:
            return None
        candidate_indices: set[int] = set()
        for gram in grams:
            candidate_indices.update(self._inverted.get(gram, ()))

        best: ContaminationMatch | None = None
        for bench_index in candidate_indices:
            bench_grams = self._benchmark_ngrams[bench_index]
            inter = grams & bench_grams
            if not inter:
                continue
            if mode == "exact":
                min_hits = int(threshold) if threshold >= 1 else 1
                overlap = float(len(inter))
                hit = len(inter) >= min_hits
            elif mode == "jaccard":
                union = grams | bench_grams
                overlap = (len(inter) / len(union)) if union else 0.0
                hit = overlap >= threshold
            elif mode == "containment":
                overlap = len(inter) / len(grams)
                hit = len(inter) > 0 if threshold <= 0.0 else overlap >= threshold
            else:
                raise ValueError(f"unknown decontamination mode: {mode}")
            if not hit:
                continue
            match = ContaminationMatch(
                doc_id=document.id,
                benchmark_id=self.benchmarks[bench_index].id,
                overlap=overlap,
                mode=mode,
                ngram_size=self.ngram_size,
                matched_ngrams=len(inter),
            )
            if best is None or match.overlap > best.overlap:
                best = match
        return best


def decontaminate(
    documents: Sequence[Document],
    config: DecontaminateConfig | None = None,
    *,
    benchmarks: Sequence[Document] | None = None,
) -> DecontaminateResult:
    cfg = config or DecontaminateConfig()
    bench_docs = list(benchmarks) if benchmarks is not None else load_benchmarks(cfg)
    if not bench_docs:
        return DecontaminateResult(kept=list(documents), dropped=[], matches=[])

    engine = NgramDecontaminator(bench_docs, ngram_size=cfg.ngram_size)
    kept: list[Document] = []
    dropped: list[DropEvent] = []
    matches: list[ContaminationMatch] = []
    for doc in documents:
        match = engine.evaluate(doc, mode=cfg.mode, threshold=cfg.threshold)
        if match is None:
            kept.append(doc)
            continue
        matches.append(match)
        if cfg.drop_contaminated:
            dropped.append(
                DropEvent(
                    doc_id=doc.id,
                    reason="benchmark_contamination",
                    detail=(
                        f"benchmark={match.benchmark_id};mode={match.mode};"
                        f"overlap={match.overlap:.4f};ngrams={match.matched_ngrams}"
                    ),
                )
            )
        else:
            kept.append(doc)
    return DecontaminateResult(kept=kept, dropped=dropped, matches=matches)
