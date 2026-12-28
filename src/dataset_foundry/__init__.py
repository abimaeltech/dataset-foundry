"""dataset-foundry: LLM training data curation pipeline."""

from dataset_foundry.decontaminate import DecontaminateConfig, decontaminate
from dataset_foundry.dedup import DedupConfig, deduplicate, exact_deduplicate
from dataset_foundry.filters import (
    LengthFilterConfig,
    QualityFilterConfig,
    apply_filters,
    compute_quality_scores,
)
from dataset_foundry.language import LanguageFilterConfig, identify_language
from dataset_foundry.models import Document, PipelineResult
from dataset_foundry.packing import PackingConfig, pack_sequences
from dataset_foundry.pipeline import PipelineConfig, PipelineRunner

__version__ = "0.1.0"

__all__ = [
    "DecontaminateConfig",
    "DedupConfig",
    "Document",
    "LanguageFilterConfig",
    "LengthFilterConfig",
    "PackingConfig",
    "PipelineConfig",
    "PipelineResult",
    "PipelineRunner",
    "QualityFilterConfig",
    "__version__",
    "apply_filters",
    "compute_quality_scores",
    "decontaminate",
    "deduplicate",
    "exact_deduplicate",
    "identify_language",
    "pack_sequences",
]
