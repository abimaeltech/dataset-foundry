"""Sequence packing bounds, strategies, and tokenizer hooks."""

from __future__ import annotations

import pytest

from dataset_foundry.models import Document
from dataset_foundry.packing import PackingConfig, pack_sequences


def _docs_from_lengths(lengths: list[int]) -> list[Document]:
    docs = []
    for i, length in enumerate(lengths):
        text = " ".join(f"tok{j}" for j in range(length))
        docs.append(Document(id=f"d{i}", text=text))
    return docs


def test_packing_empty() -> None:
    result = pack_sequences([], PackingConfig(max_seq_len=16))
    assert result.sequences == []
    assert result.stats.efficiency == 0.0


def test_ffd_respects_max_seq_len_and_eos() -> None:
    docs = _docs_from_lengths([5, 5, 5, 4, 3])
    result = pack_sequences(
        docs,
        PackingConfig(max_seq_len=12, strategy="ffd", eos_token="</s>"),
    )
    assert result.sequences
    for seq in result.sequences:
        assert seq.token_count <= 12
        assert seq.padding_tokens == 12 - seq.token_count
        if len(seq.doc_ids) > 1:
            assert "</s>" in seq.text
            assert seq.eos_count == len(seq.doc_ids) - 1
    packed_ids = [doc_id for seq in result.sequences for doc_id in seq.doc_ids]
    assert sorted(packed_ids) == [f"d{i}" for i in range(5)]
    assert 0.0 < result.stats.efficiency <= 1.0


def test_streaming_packing_also_respects_bounds() -> None:
    docs = _docs_from_lengths([6, 6, 6, 2])
    result = pack_sequences(docs, PackingConfig(max_seq_len=10, strategy="streaming"))
    for seq in result.sequences:
        assert seq.token_count <= 10
    assert result.stats.strategy == "streaming"


def test_long_document_truncate_and_drop() -> None:
    long_doc = Document(id="long", text=" ".join(f"w{i}" for i in range(30)))
    truncated = pack_sequences(
        [long_doc],
        PackingConfig(max_seq_len=8, long_doc_policy="truncate"),
    )
    assert truncated.sequences[0].token_count <= 8
    dropped = pack_sequences(
        [long_doc],
        PackingConfig(max_seq_len=8, long_doc_policy="drop"),
    )
    assert dropped.sequences == []
    assert dropped.dropped_ids == ["long"]


def test_long_document_split() -> None:
    long_doc = Document(id="long", text=" ".join(f"w{i}" for i in range(20)))
    result = pack_sequences(
        [long_doc],
        PackingConfig(max_seq_len=8, long_doc_policy="split", strategy="streaming"),
    )
    assert result.stats.documents_packed >= 2
    for seq in result.sequences:
        assert seq.token_count <= 8


def test_pluggable_tokenizer() -> None:
    def tokenizer(text: str) -> list[str]:
        return list(text.replace(" ", ""))

    docs = [Document(id="a", text="abcd"), Document(id="b", text="efgh")]
    result = pack_sequences(
        docs,
        PackingConfig(max_seq_len=10, tokenizer=tokenizer, eos_token="</s>"),
    )
    # 4 + 1 EOS + 4 = 9 tokens, fits in one sequence of length 10.
    assert len(result.sequences) == 1
    assert result.sequences[0].token_count == 9


def test_invalid_strategy() -> None:
    with pytest.raises(ValueError):
        pack_sequences([Document(id="a", text="hello world")], PackingConfig(strategy="nope"))
