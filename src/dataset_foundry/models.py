"""Core data models for documents, metrics, and pipeline results."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Document:
    """A single training document flowing through the curation pipeline."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {"id": self.id, "text": self.text}
        if self.metadata:
            record["metadata"] = dict(self.metadata)
        return record

    @classmethod
    def from_record(cls, record: dict[str, Any], fallback_id: str) -> Document:
        text = record.get("text")
        if text is None:
            text = record.get("content") or record.get("body") or ""
        if not isinstance(text, str):
            text = str(text)
        doc_id = record.get("id")
        if doc_id is None or str(doc_id).strip() == "":
            doc_id = fallback_id
        metadata = {
            key: value
            for key, value in record.items()
            if key not in {"id", "text", "content", "body"}
        }
        nested = record.get("metadata")
        if isinstance(nested, dict):
            metadata = {**nested, **{k: v for k, v in metadata.items() if k != "metadata"}}
        return cls(id=str(doc_id), text=text, metadata=metadata)


@dataclass(slots=True)
class DropEvent:
    """Why a document was removed at a pipeline stage."""

    doc_id: str
    reason: str
    detail: str = ""


@dataclass(slots=True)
class StageMetrics:
    """Per-stage audit counters collected by the pipeline runner."""

    name: str
    input_docs: int = 0
    kept_docs: int = 0
    dropped_docs: int = 0
    dropped_by_reason: dict[str, int] = field(default_factory=dict)
    input_tokens: int = 0
    kept_tokens: int = 0
    elapsed_seconds: float = 0.0
    docs_per_second: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def record_drop(self, reason: str) -> None:
        self.dropped_docs += 1
        self.dropped_by_reason[reason] = self.dropped_by_reason.get(reason, 0) + 1

    def finalize(self) -> None:
        self.kept_docs = max(0, self.input_docs - self.dropped_docs)
        if self.elapsed_seconds > 0:
            self.docs_per_second = self.input_docs / self.elapsed_seconds
        else:
            self.docs_per_second = float(self.input_docs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PackingStats:
    """Token utilization statistics produced by sequence packing."""

    sequences: int = 0
    documents_packed: int = 0
    documents_dropped: int = 0
    total_tokens: int = 0
    capacity_tokens: int = 0
    padding_tokens: int = 0
    eos_tokens: int = 0
    max_seq_len: int = 0
    efficiency: float = 0.0
    strategy: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PackedSequence:
    """One packed training sequence of bounded context length."""

    id: str
    text: str
    token_count: int
    doc_ids: list[str]
    max_seq_len: int
    padding_tokens: int
    eos_count: int

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "token_count": self.token_count,
            "doc_ids": list(self.doc_ids),
            "max_seq_len": self.max_seq_len,
            "padding_tokens": self.padding_tokens,
            "eos_count": self.eos_count,
        }


@dataclass(slots=True)
class ContaminationMatch:
    """A document that overlapped a benchmark item above the configured threshold."""

    doc_id: str
    benchmark_id: str
    overlap: float
    mode: str
    ngram_size: int
    matched_ngrams: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PipelineResult:
    """Full pipeline output: kept documents, packed sequences, and audit metrics."""

    documents: list[Document]
    packed: list[PackedSequence]
    stages: list[StageMetrics]
    packing: PackingStats
    contamination_matches: list[ContaminationMatch]
    input_docs: int
    kept_docs: int
    elapsed_seconds: float
    docs_per_second: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_docs": self.input_docs,
            "kept_docs": self.kept_docs,
            "elapsed_seconds": self.elapsed_seconds,
            "docs_per_second": self.docs_per_second,
            "packing": self.packing.to_dict(),
            "stages": [stage.to_dict() for stage in self.stages],
            "contamination_matches": [match.to_dict() for match in self.contamination_matches],
        }
