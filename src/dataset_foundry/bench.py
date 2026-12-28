"""Real CPU benchmark for the curation pipeline."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from dataset_foundry.corpus import generate_corpus
from dataset_foundry.decontaminate import DecontaminateConfig
from dataset_foundry.language import LanguageFilterConfig
from dataset_foundry.packing import PackingConfig
from dataset_foundry.pipeline import PipelineConfig, PipelineRunner, write_pipeline_outputs


def run_benchmark(
    *,
    n_docs: int = 2000,
    seed: int = 7,
    output_dir: str | Path | None = None,
    max_seq_len: int = 512,
) -> dict[str, Any]:
    """Generate a mixed corpus, run the full pipeline, and return measured metrics."""
    t_gen = time.perf_counter()
    documents = generate_corpus(n_docs, seed=seed)
    generate_seconds = time.perf_counter() - t_gen

    config = PipelineConfig(
        language=LanguageFilterConfig(allowed_languages=("en",), min_confidence=0.12),
        decontaminate=DecontaminateConfig(
            ngram_size=13,
            mode="containment",
            threshold=0.0,
            builtin_eval_sets=("sample-qa", "sample-math"),
        ),
        packing=PackingConfig(max_seq_len=max_seq_len, strategy="ffd"),
    )
    runner = PipelineRunner(config)
    t_run = time.perf_counter()
    result = runner.run(documents)
    pipeline_seconds = time.perf_counter() - t_run

    report: dict[str, Any] = {
        "n_docs": n_docs,
        "seed": seed,
        "generate_seconds": generate_seconds,
        "pipeline_seconds": pipeline_seconds,
        "docs_per_second": result.docs_per_second,
        "input_docs": result.input_docs,
        "kept_docs": result.kept_docs,
        "packed_sequences": result.packing.sequences,
        "packing_efficiency": result.packing.efficiency,
        "contamination_matches": len(result.contamination_matches),
        "stages": [stage.to_dict() for stage in result.stages],
    }
    if output_dir is not None:
        out = Path(output_dir)
        write_pipeline_outputs(result, out)
        report_path = out / "benchmark.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        report["output_dir"] = str(out)
        report["benchmark_json"] = str(report_path)
    return report
