"""Sequence packing for fixed-context LLM training windows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from dataset_foundry.models import Document, PackedSequence, PackingStats
from dataset_foundry.textutil import Tokenizer, estimate_tokens


@dataclass(slots=True)
class PackingConfig:
    max_seq_len: int = 2048
    strategy: str = "ffd"  # ffd | streaming
    eos_token: str = "</s>"
    long_doc_policy: str = "truncate"  # truncate | drop | split
    tokenizer: Tokenizer | None = None


@dataclass(slots=True)
class PackingResult:
    sequences: list[PackedSequence]
    stats: PackingStats
    dropped_ids: list[str]


@dataclass(slots=True)
class _Piece:
    doc_id: str
    text: str
    tokens: int


def _truncate_to_tokens(text: str, max_tokens: int, tokenizer: Tokenizer | None) -> str:
    if max_tokens <= 0:
        return ""
    if tokenizer is None:
        parts = text.split()
        return " ".join(parts[:max_tokens])
    encoded = tokenizer(text)
    if isinstance(encoded, int):
        # Integer-only tokenizers cannot reconstruct truncated text; keep a
        # whitespace prefix whose estimated length fits the budget.
        parts = text.split()
        return " ".join(parts[:max_tokens])
    if len(encoded) <= max_tokens:
        return text
    # Best-effort reconstruction for string tokenizers; otherwise keep a prefix.
    if encoded and isinstance(encoded[0], str):
        return " ".join(str(tok) for tok in encoded[:max_tokens])
    parts = text.split()
    return " ".join(parts[:max_tokens])


def _split_to_tokens(text: str, max_tokens: int, tokenizer: Tokenizer | None) -> list[str]:
    if tokenizer is None or (tokenizer is not None and not callable(tokenizer)):
        parts = text.split()
        return [" ".join(parts[i : i + max_tokens]) for i in range(0, len(parts), max_tokens)]
    encoded = tokenizer(text)
    if isinstance(encoded, int) or not encoded or not isinstance(encoded[0], str):
        parts = text.split()
        return [
            " ".join(parts[i : i + max_tokens])
            for i in range(0, max(len(parts), 1), max_tokens)
            if parts
        ]
    chunks: list[str] = []
    for i in range(0, len(encoded), max_tokens):
        chunks.append(" ".join(str(tok) for tok in encoded[i : i + max_tokens]))
    return chunks


def _prepare_pieces(
    documents: Sequence[Document],
    config: PackingConfig,
) -> tuple[list[_Piece], list[str]]:
    pieces: list[_Piece] = []
    dropped: list[str] = []
    eos_cost = 1 if config.eos_token else 0
    usable = config.max_seq_len
    if usable <= 0:
        raise ValueError("max_seq_len must be positive")

    for doc in documents:
        tokens = estimate_tokens(doc.text, config.tokenizer)
        if tokens <= 0:
            dropped.append(doc.id)
            continue
        if tokens <= usable:
            pieces.append(_Piece(doc_id=doc.id, text=doc.text, tokens=tokens))
            continue
        if config.long_doc_policy == "drop":
            dropped.append(doc.id)
            continue
        if config.long_doc_policy == "truncate":
            truncated = _truncate_to_tokens(doc.text, usable, config.tokenizer)
            trunc_tokens = estimate_tokens(truncated, config.tokenizer)
            if trunc_tokens <= 0:
                dropped.append(doc.id)
                continue
            pieces.append(_Piece(doc_id=doc.id, text=truncated, tokens=min(trunc_tokens, usable)))
            continue
        if config.long_doc_policy == "split":
            chunks = _split_to_tokens(doc.text, usable, config.tokenizer)
            if not chunks:
                dropped.append(doc.id)
                continue
            for index, chunk in enumerate(chunks):
                chunk_tokens = estimate_tokens(chunk, config.tokenizer)
                if chunk_tokens <= 0:
                    continue
                pieces.append(
                    _Piece(
                        doc_id=f"{doc.id}#split{index}",
                        text=chunk,
                        tokens=min(chunk_tokens, usable),
                    )
                )
            continue
        raise ValueError(f"unknown long_doc_policy: {config.long_doc_policy}")
    _ = eos_cost
    return pieces, dropped


def _fits(remaining: int, piece_tokens: int, occupied: bool, eos_cost: int) -> bool:
    needed = piece_tokens + (eos_cost if occupied else 0)
    return needed <= remaining


def _pack_first_fit(
    pieces: Sequence[_Piece],
    config: PackingConfig,
    *,
    sort_decreasing: bool,
) -> list[list[_Piece]]:
    ordered = list(pieces)
    if sort_decreasing:
        ordered.sort(key=lambda piece: (-piece.tokens, piece.doc_id))
    eos_cost = 1 if config.eos_token else 0
    bins: list[list[_Piece]] = []
    remaining: list[int] = []

    for piece in ordered:
        placed = False
        for index, bucket in enumerate(bins):
            if _fits(remaining[index], piece.tokens, occupied=bool(bucket), eos_cost=eos_cost):
                extra = eos_cost if bucket else 0
                bucket.append(piece)
                remaining[index] -= piece.tokens + extra
                placed = True
                break
        if not placed:
            if piece.tokens > config.max_seq_len:
                raise RuntimeError("piece exceeds max_seq_len after preparation")
            bins.append([piece])
            remaining.append(config.max_seq_len - piece.tokens)
    return bins


def pack_sequences(
    documents: Sequence[Document],
    config: PackingConfig | None = None,
) -> PackingResult:
    """Pack documents into fixed-length sequences separated by EOS tokens."""
    cfg = config or PackingConfig()
    if cfg.strategy not in {"ffd", "streaming"}:
        raise ValueError("strategy must be 'ffd' or 'streaming'")

    pieces, dropped = _prepare_pieces(documents, cfg)
    bins = _pack_first_fit(
        pieces,
        cfg,
        sort_decreasing=(cfg.strategy == "ffd"),
    )

    sequences: list[PackedSequence] = []
    total_tokens = 0
    eos_tokens = 0
    eos_cost = 1 if cfg.eos_token else 0

    for index, bucket in enumerate(bins):
        texts = [piece.text for piece in bucket]
        joined = f" {cfg.eos_token} ".join(texts) if cfg.eos_token else " ".join(texts)
        token_count = sum(piece.tokens for piece in bucket) + eos_cost * max(0, len(bucket) - 1)
        if token_count > cfg.max_seq_len:
            raise RuntimeError(
                f"packed sequence exceeded max_seq_len: {token_count} > {cfg.max_seq_len}"
            )
        padding = cfg.max_seq_len - token_count
        seq_eos = max(0, len(bucket) - 1) if cfg.eos_token else 0
        sequences.append(
            PackedSequence(
                id=f"pack-{index:06d}",
                text=joined,
                token_count=token_count,
                doc_ids=[piece.doc_id for piece in bucket],
                max_seq_len=cfg.max_seq_len,
                padding_tokens=padding,
                eos_count=seq_eos,
            )
        )
        total_tokens += token_count
        eos_tokens += seq_eos

    capacity = len(sequences) * cfg.max_seq_len
    padding_tokens = capacity - total_tokens
    efficiency = (total_tokens / capacity) if capacity else 0.0
    stats = PackingStats(
        sequences=len(sequences),
        documents_packed=len(pieces),
        documents_dropped=len(dropped),
        total_tokens=total_tokens,
        capacity_tokens=capacity,
        padding_tokens=padding_tokens,
        eos_tokens=eos_tokens,
        max_seq_len=cfg.max_seq_len,
        efficiency=efficiency,
        strategy=cfg.strategy,
    )
    return PackingResult(sequences=sequences, stats=stats, dropped_ids=dropped)
