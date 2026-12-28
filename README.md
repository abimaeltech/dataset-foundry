# dataset-foundry

CPU-first curation pipeline for LLM training data. `dataset-foundry` removes exact and near duplicates, applies length/quality/language filters, decontaminates against evaluation sets, packs surviving documents into fixed-length sequences, and exports JSONL or optional Parquet with per-stage audit metrics.

Part of **abimaeltech's AI Training Suite**.

## Why this exists

Raw web and document dumps are expensive to train on: duplicated passages waste tokens, boilerplate lowers quality, leaked benchmark items inflate eval scores, and short documents leave context windows half empty. This package implements those curation steps as real, deterministic CPU algorithms (stdlib + NumPy) with a streaming-friendly runner and a small CLI.

## Architecture

```mermaid
flowchart LR
  A[JSONL / JSON / TXT input] --> B[Exact dedup<br/>normalized SHA-256]
  B --> C[MinHash + LSH<br/>Jaccard near-dedup]
  C --> D[SimHash<br/>Hamming near-dedup]
  D --> E[Length filters]
  E --> F[Quality heuristics]
  F --> G[Language ID<br/>trigrams + stopwords]
  G --> H[N-gram decontamination]
  H --> I[Sequence packing<br/>FFD or streaming]
  I --> J[JSONL export]
  I --> K[Optional Parquet]
  B -.-> M[Per-stage audit metrics]
  C -.-> M
  D -.-> M
  E -.-> M
  F -.-> M
  G -.-> M
  H -.-> M
  I -.-> M
```

## Features

- **Exact deduplication** on NFKC-normalized, casefolded, whitespace-collapsed text.
- **MinHash + LSH** with configurable word/character shingles, `num_perm`, band count, and Jaccard threshold. Signatures use seeded universal hashing over a Mersenne prime.
- **SimHash** with signed bit voting, configurable n-grams, and pigeonhole lookup for a Hamming-distance threshold.
- **Length filters** for character, word, and line counts.
- **Quality heuristics**: symbol-to-word ratio, uppercase ratio, duplicate-line ratio, ellipsis/boilerplate ratio, alphanumeric ratio, average word length.
- **Language identification** for English, Portuguese, Spanish, French, and German, plus source-code detection. Allowed languages and confidence are configurable.
- **Benchmark decontamination** with configurable k-grams (default 13) and exact / Jaccard / containment overlap against user JSONL/TXT files or built-in sample eval sets.
- **Sequence packing** with EOS separators, greedy first-fit-decreasing or streaming first-fit, truncate/drop/split policies for long documents, and a pluggable tokenizer callable.
- **Pipeline audit**: input/kept/dropped counts, drop reasons, token counts, packing efficiency, and docs/sec.
- **Export**: JSONL with zero heavy dependencies; Parquet via the optional `[parquet]` extra.

## Installation

```bash
pip install -e .
pip install -e ".[parquet]"   # optional pyarrow export
pip install -e ".[dev]"       # pytest + ruff
```

Requires Python 3.11+.

## CLI

```bash
# Full curation pipeline
dataset-foundry run \
  --input examples/sample.jsonl \
  --output-dir out/sample \
  --allowed-languages en,pt \
  --language-confidence 0.1 \
  --max-seq-len 80 \
  --builtin-eval sample-qa

# Individual stages
dataset-foundry dedup --input examples/sample.jsonl --output out/dedup.jsonl
dataset-foundry filter --input examples/sample.jsonl --output out/filter.jsonl --allowed-languages en,pt
dataset-foundry decontaminate --input examples/sample.jsonl --output out/clean.jsonl --benchmark examples/benchmarks/sample_eval.jsonl
dataset-foundry pack --input out/sample/curated.jsonl --output out/packed.jsonl --max-seq-len 512 --strategy ffd
dataset-foundry stats --input examples/sample.jsonl

# Real CPU benchmark on a generated mixed corpus
dataset-foundry bench --n-docs 2000 --seed 7 --max-seq-len 512 --output-dir out/bench
```

`run` writes `curated.jsonl`, `packed.jsonl`, `audit.json`, and `contamination.json`. Pass `--parquet` to also write `.parquet` files.

## Python API

```python
from dataset_foundry import Document, PipelineConfig, PipelineRunner
from dataset_foundry.language import LanguageFilterConfig
from dataset_foundry.packing import PackingConfig

docs = [
    Document(
        id="1",
        text="The survey team followed the river valley for three days and recorded sediment layers.",
    ),
    Document(
        id="2",
        text="The survey team followed the river valley for three days and recorded sediment layers.",
    ),
]

config = PipelineConfig(
    language=LanguageFilterConfig(allowed_languages=("en",), min_confidence=0.1),
    packing=PackingConfig(max_seq_len=128, strategy="ffd"),
)
result = PipelineRunner(config).run(docs)
print(result.kept_docs, result.packing.efficiency)
print(result.stages[0].dropped_by_reason)
```

A custom tokenizer can be any callable that returns a token count or a sequence of tokens:

```python
from dataset_foundry.packing import PackingConfig, pack_sequences


def whitespace_ids(text: str) -> list[str]:
    return text.split()


packed = pack_sequences(docs, PackingConfig(max_seq_len=256, tokenizer=whitespace_ids))
```

## Measured results

All numbers below were measured in this repository on a Linux CPU runner (Python 3.12.3, NumPy 2.5.5). They are observed run output.

### Tests and lint

```text
$ pytest -q
54 passed in 7.46s

$ ruff check .
All checks passed!

$ ruff format --check .
28 files already formatted
```

### CLI smoke test

Command:

```bash
dataset-foundry run \
  --input examples/sample.jsonl \
  --output-dir /tmp/df-smoke \
  --allowed-languages en,pt \
  --language-confidence 0.1 \
  --max-seq-len 80 \
  --builtin-eval sample-qa
```

Observed summary: **12 input docs → 7 kept**, 4 packed sequences, packing efficiency **0.7063**. Stage drops: 1 exact duplicate, 1 MinHash near-duplicate, 2 length-filter rejects, 1 benchmark contamination hit. Curated JSONL retained English documents plus the Portuguese river-valley document.

### CPU benchmark

Command:

```bash
dataset-foundry bench --n-docs 2000 --seed 7 --max-seq-len 512 --output-dir /tmp/df-bench
```

Observed result on a generated mixed corpus (unique documents, exact/near duplicates, short/junk rows, Portuguese rows, and eval leakage):

| Metric | Value |
| --- | --- |
| Input documents | 2000 |
| Kept documents | 1331 |
| Pipeline time | 18.09 s |
| Throughput | 110.57 docs/s |
| Packed sequences | 473 |
| Packing efficiency | 90.69% |
| Contamination matches | 59 |

Stage drops on that run: 193 exact duplicates, 209 MinHash near-duplicates, 4 SimHash near-duplicates, 87 short documents, 84 quality rejects, 33 language rejects, 59 contaminated documents.

## Project structure

```text
dataset-foundry/
├── examples/                  # sample JSONL and benchmark files
├── src/dataset_foundry/       # library + CLI
│   ├── cli.py
│   ├── corpus.py
│   ├── decontaminate.py
│   ├── dedup.py
│   ├── export.py
│   ├── filters.py
│   ├── hashing.py
│   ├── language.py
│   ├── packing.py
│   ├── pipeline.py
│   └── ...
├── tests/                     # unit, integration, CLI, edge cases
├── pyproject.toml
├── LICENSE
└── README.md
```

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Abimael Silva.
