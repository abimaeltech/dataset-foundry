"""Built-in sample evaluation items used for decontamination smoke tests.

These are original sample prompts shipped with the package. They are not copies
of copyrighted public benchmarks; they exist so the CLI can run decontamination
without requiring an external eval dump.
"""

from __future__ import annotations

from dataset_foundry.models import Document

BUILTIN_EVAL_SETS: dict[str, list[dict[str, str]]] = {
    "sample-qa": [
        {
            "id": "sample-qa-1",
            "text": (
                "Question: Which river is traditionally cited as the longest river "
                "in South America and drains a vast tropical rainforest basin?"
            ),
        },
        {
            "id": "sample-qa-2",
            "text": (
                "Question: In supervised machine learning, what term describes a "
                "model fitting noise in the training split and failing to generalize?"
            ),
        },
        {
            "id": "sample-qa-3",
            "text": (
                "Question: Name the process by which plants convert light energy "
                "into chemical energy stored as glucose using carbon dioxide and water."
            ),
        },
        {
            "id": "sample-qa-4",
            "text": (
                "Pergunta: Qual é a capital federal do Brasil e em que planalto "
                "ela foi construída durante o século vinte?"
            ),
        },
    ],
    "sample-math": [
        {
            "id": "sample-math-1",
            "text": (
                "Problem: A rectangle has a length of 12 centimeters and a width of "
                "5 centimeters. Compute the area and the perimeter of the rectangle."
            ),
        },
        {
            "id": "sample-math-2",
            "text": (
                "Problem: If a train travels 180 kilometers in 3 hours at constant "
                "speed, what is its average speed in kilometers per hour?"
            ),
        },
    ],
}


def builtin_eval_documents(names: list[str] | None = None) -> list[Document]:
    """Return built-in evaluation documents for the requested set names."""
    selected = names or list(BUILTIN_EVAL_SETS)
    documents: list[Document] = []
    for name in selected:
        if name not in BUILTIN_EVAL_SETS:
            known = ", ".join(sorted(BUILTIN_EVAL_SETS))
            raise KeyError(f"unknown built-in eval set {name!r}; known sets: {known}")
        for item in BUILTIN_EVAL_SETS[name]:
            documents.append(
                Document(
                    id=item["id"],
                    text=item["text"],
                    metadata={"eval_set": name, "builtin": True},
                )
            )
    return documents
