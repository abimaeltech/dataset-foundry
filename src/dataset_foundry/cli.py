"""Command-line interface for dataset-foundry."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from dataset_foundry import __version__
from dataset_foundry.bench import run_benchmark
from dataset_foundry.decontaminate import DecontaminateConfig, decontaminate
from dataset_foundry.dedup import DedupConfig, deduplicate
from dataset_foundry.export import ParquetUnavailableError, export_jsonl, export_parquet
from dataset_foundry.filters import LengthFilterConfig, QualityFilterConfig, apply_filters
from dataset_foundry.io import read_documents, write_documents_jsonl
from dataset_foundry.language import LanguageFilterConfig, apply_language_filter
from dataset_foundry.models import Document
from dataset_foundry.packing import PackingConfig, pack_sequences
from dataset_foundry.pipeline import PipelineConfig, PipelineRunner, write_pipeline_outputs
from dataset_foundry.stats import corpus_stats


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except BrokenPipeError:
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dataset-foundry",
        description="Curate LLM training data: dedup, filter, decontaminate, pack, export.",
    )
    parser.add_argument("--version", action="version", version=f"dataset-foundry {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run the full curation pipeline")
    _add_io_args(run_p)
    _add_pipeline_args(run_p)
    run_p.set_defaults(func=cmd_run)

    dedup_p = sub.add_parser("dedup", help="Exact and near-deduplicate documents")
    _add_io_args(dedup_p, output_file=True)
    _add_dedup_args(dedup_p)
    dedup_p.set_defaults(func=cmd_dedup)

    filter_p = sub.add_parser("filter", help="Apply length, quality, and language filters")
    _add_io_args(filter_p, output_file=True)
    _add_filter_args(filter_p)
    filter_p.set_defaults(func=cmd_filter)

    decon_p = sub.add_parser("decontaminate", help="Drop documents that overlap benchmarks")
    _add_io_args(decon_p, output_file=True)
    _add_decontam_args(decon_p)
    decon_p.set_defaults(func=cmd_decontaminate)

    pack_p = sub.add_parser("pack", help="Pack documents into fixed-length sequences")
    _add_io_args(pack_p, output_file=True)
    pack_p.add_argument("--max-seq-len", type=int, default=2048)
    pack_p.add_argument("--strategy", choices=("ffd", "streaming"), default="ffd")
    pack_p.add_argument("--eos-token", default="</s>")
    pack_p.add_argument(
        "--long-doc-policy", choices=("truncate", "drop", "split"), default="truncate"
    )
    pack_p.set_defaults(func=cmd_pack)

    stats_p = sub.add_parser("stats", help="Print corpus statistics")
    stats_p.add_argument("--input", required=True, help="JSONL/TXT/JSON file or directory")
    stats_p.add_argument("--txt-mode", choices=("lines", "paragraphs", "document"), default="lines")
    stats_p.set_defaults(func=cmd_stats)

    bench_p = sub.add_parser("bench", help="Run a real CPU benchmark on a generated corpus")
    bench_p.add_argument("--n-docs", type=int, default=2000)
    bench_p.add_argument("--seed", type=int, default=7)
    bench_p.add_argument("--max-seq-len", type=int, default=512)
    bench_p.add_argument("--output-dir", default=None)
    bench_p.set_defaults(func=cmd_bench)

    return parser


def _add_io_args(parser: argparse.ArgumentParser, *, output_file: bool = False) -> None:
    parser.add_argument("--input", required=True, help="JSONL/TXT/JSON file or directory")
    if output_file:
        parser.add_argument("--output", required=True, help="Output JSONL path")
    else:
        parser.add_argument("--output-dir", required=True, help="Directory for pipeline outputs")
    parser.add_argument("--txt-mode", choices=("lines", "paragraphs", "document"), default="lines")
    parser.add_argument(
        "--parquet",
        action="store_true",
        help="Also write Parquet (requires dataset-foundry[parquet])",
    )


def _add_dedup_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--no-exact", action="store_true")
    parser.add_argument("--no-minhash", action="store_true")
    parser.add_argument("--no-simhash", action="store_true")
    parser.add_argument("--shingle-size", type=int, default=3)
    parser.add_argument("--shingle-mode", choices=("word", "char"), default="word")
    parser.add_argument("--num-perm", type=int, default=128)
    parser.add_argument("--lsh-bands", type=int, default=16)
    parser.add_argument("--jaccard-threshold", type=float, default=0.8)
    parser.add_argument("--hamming-threshold", type=int, default=3)
    parser.add_argument("--simhash-ngram", type=int, default=3)


def _add_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--min-chars", type=int, default=32)
    parser.add_argument("--max-chars", type=int, default=100_000)
    parser.add_argument("--min-words", type=int, default=8)
    parser.add_argument("--max-words", type=int, default=100_000)
    parser.add_argument("--allowed-languages", default="en")
    parser.add_argument("--language-confidence", type=float, default=0.18)
    parser.add_argument("--allow-code", action="store_true")
    parser.add_argument("--skip-language", action="store_true")


def _add_decontam_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--benchmark", action="append", default=[], help="Benchmark JSONL/TXT path")
    parser.add_argument(
        "--builtin-eval",
        action="append",
        default=[],
        help="Built-in eval set name (sample-qa, sample-math)",
    )
    parser.add_argument("--ngram-size", type=int, default=13)
    parser.add_argument(
        "--mode", choices=("exact", "jaccard", "containment"), default="containment"
    )
    parser.add_argument("--threshold", type=float, default=0.0)


def _add_pipeline_args(parser: argparse.ArgumentParser) -> None:
    _add_dedup_args(parser)
    _add_filter_args(parser)
    _add_decontam_args(parser)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--pack-strategy", choices=("ffd", "streaming"), default="ffd")
    parser.add_argument("--eos-token", default="</s>")
    parser.add_argument("--skip-packing", action="store_true")
    parser.add_argument("--skip-decontaminate", action="store_true")


def _parse_languages(raw: str, *, allow_code: bool) -> tuple[str, ...]:
    langs = tuple(part.strip().casefold() for part in raw.split(",") if part.strip())
    if allow_code and "code" not in langs:
        langs = (*langs, "code")
    return langs or ("en",)


def _dedup_config(args: argparse.Namespace) -> DedupConfig:
    return DedupConfig(
        exact=not args.no_exact,
        minhash=not args.no_minhash,
        simhash=not args.no_simhash,
        shingle_size=args.shingle_size,
        shingle_mode=args.shingle_mode,
        num_perm=args.num_perm,
        lsh_bands=args.lsh_bands,
        jaccard_threshold=args.jaccard_threshold,
        hamming_threshold=args.hamming_threshold,
        simhash_ngram=args.simhash_ngram,
    )


def _load(args: argparse.Namespace) -> list[Document]:
    return read_documents(args.input, txt_mode=args.txt_mode)


def _maybe_parquet(path: str, documents: list[Document], enabled: bool) -> None:
    if not enabled:
        return
    parquet_path = str(Path(path).with_suffix(".parquet"))
    export_parquet(parquet_path, documents)


def cmd_run(args: argparse.Namespace) -> int:
    documents = _load(args)
    builtin = tuple(args.builtin_eval) if args.builtin_eval else ("sample-qa", "sample-math")
    if args.skip_decontaminate:
        builtin = ()
        benchmarks: tuple[str, ...] = ()
    else:
        benchmarks = tuple(args.benchmark)
        if not benchmarks and not args.builtin_eval:
            builtin = ("sample-qa", "sample-math")
    config = PipelineConfig(
        dedup=_dedup_config(args),
        length=LengthFilterConfig(
            min_chars=args.min_chars,
            max_chars=args.max_chars,
            min_words=args.min_words,
            max_words=args.max_words,
        ),
        language=LanguageFilterConfig(
            allowed_languages=_parse_languages(args.allowed_languages, allow_code=args.allow_code),
            min_confidence=args.language_confidence,
        ),
        decontaminate=DecontaminateConfig(
            ngram_size=args.ngram_size,
            mode=args.mode,
            threshold=args.threshold,
            benchmark_paths=benchmarks,
            builtin_eval_sets=() if args.skip_decontaminate else builtin,
        ),
        packing=PackingConfig(
            max_seq_len=args.max_seq_len,
            strategy=args.pack_strategy,
            eos_token=args.eos_token,
        ),
        enable_language=not args.skip_language,
        enable_decontaminate=not args.skip_decontaminate,
        enable_packing=not args.skip_packing,
        enable_exact_dedup=not args.no_exact,
        enable_minhash=not args.no_minhash,
        enable_simhash=not args.no_simhash,
    )
    result = PipelineRunner(config).run(documents)
    try:
        paths = write_pipeline_outputs(result, args.output_dir, parquet=args.parquet)
    except ParquetUnavailableError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    summary = {
        "input_docs": result.input_docs,
        "kept_docs": result.kept_docs,
        "packed_sequences": result.packing.sequences,
        "packing_efficiency": round(result.packing.efficiency, 4),
        "elapsed_seconds": round(result.elapsed_seconds, 4),
        "docs_per_second": round(result.docs_per_second, 2),
        "outputs": paths,
        "stages": [
            {
                "name": stage.name,
                "input_docs": stage.input_docs,
                "kept_docs": stage.kept_docs,
                "dropped_docs": stage.dropped_docs,
                "dropped_by_reason": stage.dropped_by_reason,
                "docs_per_second": round(stage.docs_per_second, 2),
            }
            for stage in result.stages
        ],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_dedup(args: argparse.Namespace) -> int:
    documents = _load(args)
    result = deduplicate(documents, _dedup_config(args))
    write_documents_jsonl(args.output, result.kept)
    _maybe_parquet(args.output, result.kept, args.parquet)
    print(
        json.dumps(
            {
                "input_docs": len(documents),
                "kept_docs": len(result.kept),
                "dropped_docs": len(result.dropped),
                "clusters": len(result.clusters),
            },
            indent=2,
        )
    )
    return 0


def cmd_filter(args: argparse.Namespace) -> int:
    documents = _load(args)
    filtered = apply_filters(
        documents,
        length=LengthFilterConfig(
            min_chars=args.min_chars,
            max_chars=args.max_chars,
            min_words=args.min_words,
            max_words=args.max_words,
        ),
        quality=QualityFilterConfig(),
    )
    kept = filtered.kept
    dropped = list(filtered.dropped)
    if not args.skip_language:
        lang = apply_language_filter(
            kept,
            LanguageFilterConfig(
                allowed_languages=_parse_languages(
                    args.allowed_languages, allow_code=args.allow_code
                ),
                min_confidence=args.language_confidence,
            ),
        )
        kept = lang.kept
        dropped.extend(lang.dropped)
    write_documents_jsonl(args.output, kept)
    _maybe_parquet(args.output, kept, args.parquet)
    reasons: dict[str, int] = {}
    for event in dropped:
        reasons[event.reason] = reasons.get(event.reason, 0) + 1
    print(
        json.dumps(
            {
                "input_docs": len(documents),
                "kept_docs": len(kept),
                "dropped_docs": len(dropped),
                "dropped_by_reason": reasons,
            },
            indent=2,
        )
    )
    return 0


def cmd_decontaminate(args: argparse.Namespace) -> int:
    documents = _load(args)
    builtin = tuple(args.builtin_eval)
    if not args.benchmark and not builtin:
        builtin = ("sample-qa", "sample-math")
    result = decontaminate(
        documents,
        DecontaminateConfig(
            ngram_size=args.ngram_size,
            mode=args.mode,
            threshold=args.threshold,
            benchmark_paths=tuple(args.benchmark),
            builtin_eval_sets=builtin,
        ),
    )
    write_documents_jsonl(args.output, result.kept)
    _maybe_parquet(args.output, result.kept, args.parquet)
    print(
        json.dumps(
            {
                "input_docs": len(documents),
                "kept_docs": len(result.kept),
                "dropped_docs": len(result.dropped),
                "matches": [match.to_dict() for match in result.matches],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_pack(args: argparse.Namespace) -> int:
    documents = _load(args)
    result = pack_sequences(
        documents,
        PackingConfig(
            max_seq_len=args.max_seq_len,
            strategy=args.strategy,
            eos_token=args.eos_token,
            long_doc_policy=args.long_doc_policy,
        ),
    )
    records = [seq.to_record() for seq in result.sequences]
    export_jsonl(args.output, records=records)
    if args.parquet:
        from dataset_foundry.export import export_packed_parquet

        export_packed_parquet(str(Path(args.output).with_suffix(".parquet")), result.sequences)
    print(json.dumps(result.stats.to_dict(), indent=2))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    documents = read_documents(args.input, txt_mode=args.txt_mode)
    print(json.dumps(corpus_stats(documents), indent=2, ensure_ascii=False))
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    report = run_benchmark(
        n_docs=args.n_docs,
        seed=args.seed,
        output_dir=args.output_dir,
        max_seq_len=args.max_seq_len,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
