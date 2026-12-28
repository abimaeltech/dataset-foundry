"""JSONL export and optional Parquet export."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from dataset_foundry.io import write_jsonl
from dataset_foundry.models import Document, PackedSequence


class ParquetUnavailableError(RuntimeError):
    """Raised when Parquet export is requested but pyarrow is not installed."""


def export_jsonl(
    path: str | Path,
    documents: Sequence[Document] | None = None,
    *,
    records: Iterable[dict[str, Any]] | None = None,
) -> int:
    if records is None:
        if documents is None:
            raise ValueError("export_jsonl requires documents or records")
        records = (doc.to_record() for doc in documents)
    return write_jsonl(path, records)


def export_packed_jsonl(path: str | Path, sequences: Sequence[PackedSequence]) -> int:
    return write_jsonl(path, (seq.to_record() for seq in sequences))


def _require_pyarrow() -> Any:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ParquetUnavailableError(
            "Parquet export requires the optional dependency pyarrow. "
            'Install it with: pip install "dataset-foundry[parquet]"'
        ) from exc
    return pa, pq


def export_parquet(
    path: str | Path,
    documents: Sequence[Document],
) -> int:
    pa, pq = _require_pyarrow()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    ids = [doc.id for doc in documents]
    texts = [doc.text for doc in documents]
    metadata = [json.dumps(doc.metadata, ensure_ascii=False) for doc in documents]
    table = pa.table({"id": ids, "text": texts, "metadata": metadata})
    pq.write_table(table, target)
    return len(documents)


def export_packed_parquet(path: str | Path, sequences: Sequence[PackedSequence]) -> int:
    pa, pq = _require_pyarrow()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "id": [seq.id for seq in sequences],
            "text": [seq.text for seq in sequences],
            "token_count": [seq.token_count for seq in sequences],
            "doc_ids": [json.dumps(seq.doc_ids) for seq in sequences],
            "max_seq_len": [seq.max_seq_len for seq in sequences],
            "padding_tokens": [seq.padding_tokens for seq in sequences],
            "eos_count": [seq.eos_count for seq in sequences],
        }
    )
    pq.write_table(table, target)
    return len(sequences)


def parquet_available() -> bool:
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        return False
    return True
