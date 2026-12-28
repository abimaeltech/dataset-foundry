"""Composable curation pipeline with per-stage audit metrics."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from dataset_foundry.decontaminate import DecontaminateConfig, decontaminate
from dataset_foundry.dedup import (
    DedupConfig,
    exact_deduplicate,
    minhash_deduplicate,
    simhash_deduplicate,
)
from dataset_foundry.export import (
    export_jsonl,
    export_packed_jsonl,
    export_packed_parquet,
    export_parquet,
)
from dataset_foundry.filters import (
    LengthFilterConfig,
    QualityFilterConfig,
    apply_length_filter,
    apply_quality_filter,
)
from dataset_foundry.io import iter_documents
from dataset_foundry.language import LanguageFilterConfig, apply_language_filter
from dataset_foundry.models import (
    ContaminationMatch,
    Document,
    DropEvent,
    PackedSequence,
    PackingStats,
    PipelineResult,
    StageMetrics,
)
from dataset_foundry.packing import PackingConfig, pack_sequences
from dataset_foundry.textutil import Tokenizer, estimate_tokens

StageFn = Callable[[list[Document]], tuple[list[Document], list[DropEvent], dict]]


@dataclass(slots=True)
class PipelineConfig:
    """End-to-end curation configuration."""

    dedup: DedupConfig = field(default_factory=DedupConfig)
    length: LengthFilterConfig = field(default_factory=LengthFilterConfig)
    quality: QualityFilterConfig = field(default_factory=QualityFilterConfig)
    language: LanguageFilterConfig = field(default_factory=LanguageFilterConfig)
    decontaminate: DecontaminateConfig = field(default_factory=DecontaminateConfig)
    packing: PackingConfig = field(default_factory=PackingConfig)
    enable_exact_dedup: bool = True
    enable_minhash: bool = True
    enable_simhash: bool = True
    enable_length: bool = True
    enable_quality: bool = True
    enable_language: bool = True
    enable_decontaminate: bool = True
    enable_packing: bool = True
    tokenizer: Tokenizer | None = None


def load_documents(path: str | Path, *, txt_mode: str = "lines") -> list[Document]:
    return list(iter_documents(path, txt_mode=txt_mode))


class PipelineRunner:
    """Streaming-friendly runner that applies stages in order and records metrics."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        if self.config.tokenizer is not None:
            self.config.packing.tokenizer = self.config.tokenizer

    def run(self, documents: Sequence[Document]) -> PipelineResult:
        started = time.perf_counter()
        current = list(documents)
        stages: list[StageMetrics] = []
        contamination_matches: list[ContaminationMatch] = []
        tokenizer = self.config.tokenizer or self.config.packing.tokenizer

        def token_count(docs: Sequence[Document]) -> int:
            return sum(estimate_tokens(doc.text, tokenizer) for doc in docs)

        def run_stage(
            name: str,
            enabled: bool,
            fn: Callable[[list[Document]], tuple[list[Document], list[DropEvent], dict]],
        ) -> None:
            nonlocal current
            metrics = StageMetrics(
                name=name, input_docs=len(current), input_tokens=token_count(current)
            )
            t0 = time.perf_counter()
            if not enabled:
                metrics.kept_docs = len(current)
                metrics.kept_tokens = metrics.input_tokens
                metrics.elapsed_seconds = time.perf_counter() - t0
                metrics.extra["skipped"] = True
                metrics.finalize()
                stages.append(metrics)
                return
            kept, dropped, extra = fn(current)
            for event in dropped:
                metrics.record_drop(event.reason)
            current = kept
            metrics.kept_tokens = token_count(current)
            metrics.elapsed_seconds = time.perf_counter() - t0
            metrics.extra.update(extra)
            metrics.finalize()
            stages.append(metrics)

        run_stage(
            "exact_dedup",
            self.config.enable_exact_dedup and self.config.dedup.exact,
            lambda docs: _wrap_dedup(exact_deduplicate(docs)),
        )
        run_stage(
            "minhash_lsh",
            self.config.enable_minhash and self.config.dedup.minhash,
            lambda docs: _wrap_dedup(minhash_deduplicate(docs, self.config.dedup)),
        )
        run_stage(
            "simhash",
            self.config.enable_simhash and self.config.dedup.simhash,
            lambda docs: _wrap_dedup(simhash_deduplicate(docs, self.config.dedup)),
        )
        run_stage(
            "length_filter",
            self.config.enable_length,
            lambda docs: _wrap_filter(apply_length_filter(docs, self.config.length)),
        )
        run_stage(
            "quality_filter",
            self.config.enable_quality,
            lambda docs: _wrap_filter(apply_quality_filter(docs, self.config.quality)),
        )
        run_stage(
            "language_filter",
            self.config.enable_language,
            lambda docs: _wrap_filter(apply_language_filter(docs, self.config.language)),
        )

        def _decontam(docs: list[Document]) -> tuple[list[Document], list[DropEvent], dict]:
            result = decontaminate(docs, self.config.decontaminate)
            contamination_matches.extend(result.matches)
            extra = {
                "matches": len(result.matches),
                "ngram_size": self.config.decontaminate.ngram_size,
                "mode": self.config.decontaminate.mode,
            }
            return result.kept, result.dropped, extra

        run_stage(
            "decontaminate",
            self.config.enable_decontaminate,
            _decontam,
        )

        packed: list[PackedSequence] = []
        packing_stats = PackingStats()
        pack_metrics = StageMetrics(
            name="sequence_packing",
            input_docs=len(current),
            input_tokens=token_count(current),
        )
        t0 = time.perf_counter()
        if self.config.enable_packing:
            packed_result = pack_sequences(current, self.config.packing)
            packed = packed_result.sequences
            packing_stats = packed_result.stats
            for doc_id in packed_result.dropped_ids:
                pack_metrics.record_drop("pack_dropped")
                _ = doc_id
            pack_metrics.kept_docs = packing_stats.documents_packed
            pack_metrics.kept_tokens = packing_stats.total_tokens
            pack_metrics.extra.update(packing_stats.to_dict())
        else:
            pack_metrics.kept_docs = len(current)
            pack_metrics.kept_tokens = pack_metrics.input_tokens
            pack_metrics.extra["skipped"] = True
        pack_metrics.elapsed_seconds = time.perf_counter() - t0
        pack_metrics.finalize()
        stages.append(pack_metrics)

        elapsed = time.perf_counter() - started
        input_docs = len(documents)
        docs_per_second = (input_docs / elapsed) if elapsed > 0 else float(input_docs)
        return PipelineResult(
            documents=current,
            packed=packed,
            stages=stages,
            packing=packing_stats,
            contamination_matches=contamination_matches,
            input_docs=input_docs,
            kept_docs=len(current),
            elapsed_seconds=elapsed,
            docs_per_second=docs_per_second,
        )

    def run_path(self, path: str | Path, *, txt_mode: str = "lines") -> PipelineResult:
        return self.run(load_documents(path, txt_mode=txt_mode))


def _wrap_dedup(result) -> tuple[list[Document], list[DropEvent], dict]:
    return result.kept, result.dropped, {"clusters": len(result.clusters)}


def _wrap_filter(result) -> tuple[list[Document], list[DropEvent], dict]:
    return result.kept, result.dropped, {}


def write_pipeline_outputs(
    result: PipelineResult,
    output_dir: str | Path,
    *,
    parquet: bool = False,
) -> dict[str, str]:
    """Write curated documents, packed sequences, and audit metrics."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "documents_jsonl": str(out / "curated.jsonl"),
        "packed_jsonl": str(out / "packed.jsonl"),
        "audit_json": str(out / "audit.json"),
        "contamination_json": str(out / "contamination.json"),
    }
    export_jsonl(paths["documents_jsonl"], result.documents)
    export_packed_jsonl(paths["packed_jsonl"], result.packed)
    Path(paths["audit_json"]).write_text(
        _dumps(result.to_dict()),
        encoding="utf-8",
    )
    Path(paths["contamination_json"]).write_text(
        _dumps([match.to_dict() for match in result.contamination_matches]),
        encoding="utf-8",
    )
    if parquet:
        paths["documents_parquet"] = str(out / "curated.parquet")
        paths["packed_parquet"] = str(out / "packed.parquet")
        export_parquet(paths["documents_parquet"], result.documents)
        export_packed_parquet(paths["packed_parquet"], result.packed)
    return paths


def _dumps(payload: object) -> str:
    import json

    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
