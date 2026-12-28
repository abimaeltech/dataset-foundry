"""Streaming document readers for JSONL, JSON, TXT, and directories."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from dataset_foundry.models import Document

_JSONL_SUFFIXES = {".jsonl", ".ndjson"}
_JSON_SUFFIXES = {".json"}
_TXT_SUFFIXES = {".txt", ".text"}


def read_documents(path: str | Path, *, txt_mode: str = "lines") -> list[Document]:
    """Load documents from a file or a directory of supported files."""
    return list(iter_documents(path, txt_mode=txt_mode))


def iter_documents(path: str | Path, *, txt_mode: str = "lines") -> Iterator[Document]:
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"input path not found: {target}")
    if target.is_dir():
        files = sorted(
            p
            for p in target.rglob("*")
            if p.is_file()
            and p.suffix.lower() in (_JSONL_SUFFIXES | _JSON_SUFFIXES | _TXT_SUFFIXES)
        )
        counter = 0
        for file_path in files:
            for doc in iter_documents(file_path, txt_mode=txt_mode):
                if doc.id.startswith("doc-"):
                    doc = Document(
                        id=f"{file_path.stem}-{doc.id}",
                        text=doc.text,
                        metadata=doc.metadata,
                    )
                yield doc
                counter += 1
        _ = counter
        return
    suffix = target.suffix.lower()
    if suffix in _JSONL_SUFFIXES:
        yield from _iter_jsonl(target)
        return
    if suffix in _JSON_SUFFIXES:
        yield from _iter_json(target)
        return
    if suffix in _TXT_SUFFIXES or suffix == "":
        yield from _iter_txt(target, txt_mode=txt_mode)
        return
    raise ValueError(f"unsupported input suffix {suffix!r} for {target}")


def _iter_jsonl(path: Path) -> Iterator[Document]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on {path}:{line_no}: {exc}") from exc
            if isinstance(record, str):
                yield Document(id=f"doc-{line_no:06d}", text=record)
                continue
            if not isinstance(record, dict):
                raise ValueError(f"JSONL records must be objects or strings at {path}:{line_no}")
            yield Document.from_record(record, fallback_id=f"doc-{line_no:06d}")


def _iter_json(path: Path) -> Iterator[Document]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "documents" in payload:
        payload = payload["documents"]
    if isinstance(payload, dict):
        yield Document.from_record(payload, fallback_id="doc-000001")
        return
    if not isinstance(payload, list):
        raise ValueError(f"JSON input must be an object or array: {path}")
    for index, item in enumerate(payload, start=1):
        if isinstance(item, str):
            yield Document(id=f"doc-{index:06d}", text=item)
        elif isinstance(item, dict):
            yield Document.from_record(item, fallback_id=f"doc-{index:06d}")
        else:
            raise ValueError(f"unsupported JSON item at index {index} in {path}")


def _iter_txt(path: Path, *, txt_mode: str) -> Iterator[Document]:
    text = path.read_text(encoding="utf-8")
    if txt_mode == "document":
        yield Document(id=path.stem, text=text)
        return
    if txt_mode == "paragraphs":
        chunks = [chunk.strip() for chunk in text.split("\n\n")]
        for index, chunk in enumerate((c for c in chunks if c), start=1):
            yield Document(id=f"{path.stem}-{index:06d}", text=chunk)
        return
    if txt_mode != "lines":
        raise ValueError("txt_mode must be 'lines', 'paragraphs', or 'document'")
    for index, line in enumerate(text.splitlines(), start=1):
        if line.strip():
            yield Document(id=f"{path.stem}-{index:06d}", text=line)


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def write_documents_jsonl(path: str | Path, documents: Iterable[Document]) -> int:
    return write_jsonl(path, (doc.to_record() for doc in documents))
