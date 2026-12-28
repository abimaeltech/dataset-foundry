"""I/O, JSONL export, and optional Parquet export tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from dataset_foundry.export import (
    ParquetUnavailableError,
    export_jsonl,
    export_parquet,
    parquet_available,
)
from dataset_foundry.io import read_documents, write_documents_jsonl
from dataset_foundry.models import Document


def test_read_sample_jsonl(sample_jsonl: Path) -> None:
    docs = read_documents(sample_jsonl)
    assert len(docs) >= 8
    assert docs[0].id == "en-river-1"
    assert "river valley" in docs[0].text


def test_read_txt_and_json(tmp_path: Path) -> None:
    txt = tmp_path / "lines.txt"
    txt.write_text("first document line\n\nsecond document line\n", encoding="utf-8")
    docs = read_documents(txt, txt_mode="lines")
    assert len(docs) == 2

    payload = tmp_path / "docs.json"
    payload.write_text(
        '[{"id": "j1", "text": "json document text here"}]',
        encoding="utf-8",
    )
    json_docs = read_documents(payload)
    assert json_docs[0].id == "j1"


def test_jsonl_roundtrip(tmp_path: Path, portuguese_text: str) -> None:
    docs = [
        Document(id="en", text="English document with enough tokens to store."),
        Document(id="pt", text=portuguese_text),
    ]
    path = tmp_path / "out.jsonl"
    write_documents_jsonl(path, docs)
    loaded = read_documents(path)
    assert [doc.id for doc in loaded] == ["en", "pt"]
    assert loaded[1].text == portuguese_text


def test_export_jsonl_records(tmp_path: Path) -> None:
    path = tmp_path / "recs.jsonl"
    count = export_jsonl(path, records=[{"id": "1", "text": "abc"}])
    assert count == 1
    assert path.read_text(encoding="utf-8").startswith("{")


def test_parquet_optional(tmp_path: Path) -> None:
    docs = [Document(id="p", text="parquet row with unicode ação")]
    path = tmp_path / "docs.parquet"
    if parquet_available():
        n = export_parquet(path, docs)
        assert n == 1
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        assert table.column("id").to_pylist() == ["p"]
        assert "ação" in table.column("text").to_pylist()[0]
    else:
        with pytest.raises(ParquetUnavailableError):
            export_parquet(path, docs)


def test_missing_input_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_documents(tmp_path / "missing.jsonl")
