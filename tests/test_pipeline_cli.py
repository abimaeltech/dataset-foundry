"""Pipeline integration, CLI end-to-end, and benchmark smoke tests."""

from __future__ import annotations

import json
from pathlib import Path

from dataset_foundry.bench import run_benchmark
from dataset_foundry.cli import main
from dataset_foundry.corpus import generate_corpus
from dataset_foundry.decontaminate import DecontaminateConfig
from dataset_foundry.language import LanguageFilterConfig
from dataset_foundry.models import Document
from dataset_foundry.packing import PackingConfig
from dataset_foundry.pipeline import PipelineConfig, PipelineRunner, write_pipeline_outputs
from dataset_foundry.stats import corpus_stats


def test_pipeline_empty_input() -> None:
    result = PipelineRunner().run([])
    assert result.input_docs == 0
    assert result.kept_docs == 0
    assert result.packed == []
    assert result.stages


def test_pipeline_end_to_end_sample(sample_jsonl: Path, tmp_path: Path) -> None:
    from dataset_foundry.io import read_documents

    docs = read_documents(sample_jsonl)
    config = PipelineConfig(
        language=LanguageFilterConfig(allowed_languages=("en", "pt"), min_confidence=0.1),
        decontaminate=DecontaminateConfig(
            ngram_size=13,
            mode="containment",
            builtin_eval_sets=("sample-qa",),
        ),
        packing=PackingConfig(max_seq_len=64, strategy="ffd"),
    )
    result = PipelineRunner(config).run(docs)
    assert result.input_docs == len(docs)
    assert result.kept_docs < result.input_docs
    assert result.kept_docs >= 3
    reasons = {}
    for stage in result.stages:
        reasons.update(stage.dropped_by_reason)
    assert "exact_duplicate" in reasons
    assert "benchmark_contamination" in reasons
    assert result.packing.sequences >= 1
    assert 0.0 < result.packing.efficiency <= 1.0
    for seq in result.packed:
        assert seq.token_count <= 64

    paths = write_pipeline_outputs(result, tmp_path)
    curated = Path(paths["documents_jsonl"]).read_text(encoding="utf-8").strip().splitlines()
    assert len(curated) == result.kept_docs
    audit = json.loads(Path(paths["audit_json"]).read_text(encoding="utf-8"))
    assert audit["kept_docs"] == result.kept_docs
    assert audit["stages"]


def test_cli_run_dedup_filter_pack_stats_bench(sample_jsonl: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    rc = main(
        [
            "run",
            "--input",
            str(sample_jsonl),
            "--output-dir",
            str(out_dir),
            "--allowed-languages",
            "en,pt",
            "--language-confidence",
            "0.1",
            "--max-seq-len",
            "80",
            "--builtin-eval",
            "sample-qa",
        ]
    )
    assert rc == 0
    assert (out_dir / "curated.jsonl").exists()
    assert (out_dir / "packed.jsonl").exists()
    assert (out_dir / "audit.json").exists()
    curated_lines = (out_dir / "curated.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert curated_lines

    dedup_out = tmp_path / "dedup.jsonl"
    assert main(["dedup", "--input", str(sample_jsonl), "--output", str(dedup_out)]) == 0
    assert dedup_out.exists()

    filter_out = tmp_path / "filter.jsonl"
    assert (
        main(
            [
                "filter",
                "--input",
                str(sample_jsonl),
                "--output",
                str(filter_out),
                "--allowed-languages",
                "en,pt",
                "--language-confidence",
                "0.1",
            ]
        )
        == 0
    )

    decon_out = tmp_path / "decon.jsonl"
    assert (
        main(
            [
                "decontaminate",
                "--input",
                str(sample_jsonl),
                "--output",
                str(decon_out),
                "--builtin-eval",
                "sample-qa",
            ]
        )
        == 0
    )

    pack_out = tmp_path / "pack.jsonl"
    assert (
        main(
            [
                "pack",
                "--input",
                str(out_dir / "curated.jsonl"),
                "--output",
                str(pack_out),
                "--max-seq-len",
                "64",
            ]
        )
        == 0
    )
    packed = [
        json.loads(line) for line in pack_out.read_text(encoding="utf-8").splitlines() if line
    ]
    assert packed
    assert all(item["token_count"] <= 64 for item in packed)

    assert main(["stats", "--input", str(sample_jsonl)]) == 0
    assert main(["bench", "--n-docs", "40", "--seed", "3", "--max-seq-len", "64"]) == 0


def test_cli_missing_command_fails() -> None:
    try:
        main([])
    except SystemExit as exc:
        assert exc.code != 0
    else:
        raise AssertionError("expected SystemExit for missing subcommand")


def test_generate_corpus_and_benchmark_are_real() -> None:
    docs = generate_corpus(30, seed=1)
    assert len(docs) == 30
    assert all(isinstance(doc, Document) for doc in docs)
    report = run_benchmark(n_docs=30, seed=1, max_seq_len=64)
    assert report["input_docs"] == 30
    assert report["pipeline_seconds"] > 0
    assert report["docs_per_second"] > 0
    assert "stages" in report


def test_corpus_stats_empty_and_nonempty(english_docs: list[Document]) -> None:
    empty = corpus_stats([])
    assert empty["documents"] == 0
    stats = corpus_stats(english_docs)
    assert stats["documents"] == 2
    assert stats["tokens"] > 0
    assert "en" in stats["languages"]
