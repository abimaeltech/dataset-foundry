"""Shared fixtures for dataset-foundry tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from dataset_foundry.models import Document

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def sample_jsonl() -> Path:
    return EXAMPLES / "sample.jsonl"


@pytest.fixture
def english_docs() -> list[Document]:
    return [
        Document(
            id="a",
            text=(
                "The survey team followed the river valley for three days and recorded "
                "sediment layers along the eastern bank of the channel."
            ),
        ),
        Document(
            id="b",
            text=(
                "The compiler rewrote the intermediate representation before register "
                "allocation began and measured spill counts on the benchmark suite."
            ),
        ),
    ]


@pytest.fixture
def portuguese_text() -> str:
    return (
        "A equipe de pesquisa atravessou o vale do rio durante três dias e registrou "
        "camadas de sedimento na margem leste com anotações cuidadosas sobre a cheia."
    )
