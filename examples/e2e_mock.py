"""End-to-end example: a toy retriever scored against a small hand-built dataset.

Run from the project root::

    python examples/e2e_mock.py

Writes ``examples/output/report.json`` and prints a short summary.

This exists both as user-facing documentation and as the smoke test for the
full stack: loader → evaluator → metrics → reporter.
"""

from __future__ import annotations

import json
from pathlib import Path

from rageval import Evaluator
from rageval.core.types import Document
from rageval.datasets import load_custom
from rageval.metrics import MAPAtK, MRR, NDCGAtK, PrecisionAtK, RecallAtK
from rageval.report import HTMLReporter, JSONReporter

HERE = Path(__file__).parent
DATA_PATH = HERE / "data" / "toy_dataset.json"
OUTPUT_PATH = HERE / "output" / "report.json"
HTML_OUTPUT_PATH = HERE / "output" / "report.html"


# ----------------------------------------------------------------------
# Fake corpus + toy retriever
# ----------------------------------------------------------------------
CORPUS: dict[str, str] = {
    "d_vitd_cancer": "Vitamin D supplementation shows modest reduction in cancer mortality risk.",
    "d_vitd_bones": "Vitamin D is essential for calcium absorption and bone health.",
    "d_exercise": "Regular exercise lowers cardiovascular disease risk.",
    "d_sleep": "Adults need 7-9 hours of sleep for optimal health.",
    "d_water": "Adequate hydration supports kidney function and cognition.",
    "d_cancer_diet": "A diet rich in vegetables is associated with lower cancer risk.",
    "d_beta_carotene": "High-dose beta-carotene supplements may increase lung cancer risk in smokers.",
    "d_aspirin": "Low-dose aspirin is linked to reduced colorectal cancer incidence.",
    "d_sugar": "Excessive sugar intake is linked to metabolic disease.",
    "d_salt": "High sodium diets are associated with elevated blood pressure.",
}


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in text.split() if len(t) > 2}


class ToyKeywordRetriever:
    """A deliberately-mediocre retriever: ranks docs by token-overlap count.

    It's not meant to be good — it's meant to exercise the full eval loop
    with real-looking per-query scores (some hits, some misses).
    """

    def __init__(self, corpus: dict[str, str]) -> None:
        self._docs = [Document(id=doc_id, content=content) for doc_id, content in corpus.items()]

    def retrieve(self, query: str, k: int = 5) -> list[Document]:
        query_tokens = _tokens(query)
        scored = [
            (len(query_tokens & _tokens(doc.content)), -i, doc)
            for i, doc in enumerate(self._docs)
        ]
        scored.sort(reverse=True)
        return [doc for _, _, doc in scored[:k]]


# ----------------------------------------------------------------------
# A pipeline wrapper that lets us inject a deterministic retrieval failure
# on a known query_id so we can verify the error_stage path end-to-end.
# ----------------------------------------------------------------------
class FlakyRetriever:
    def __init__(self, inner: ToyKeywordRetriever, fail_queries: set[str]) -> None:
        self._inner = inner
        self._fail_queries = fail_queries

    def retrieve(self, query: str, k: int = 5) -> list[Document]:
        if query in self._fail_queries:
            raise RuntimeError(f"Simulated retrieval failure for: {query}")
        return self._inner.retrieve(query, k=k)


# ----------------------------------------------------------------------
# Build the toy dataset on the fly, then run the full loop.
# ----------------------------------------------------------------------
def _ensure_dataset() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists():
        return
    dataset = [
        {
            "query_id": "q_vitd",
            "query": "Does vitamin D prevent cancer mortality?",
            "expected_answer": "Vitamin D supplementation shows modest reduction in cancer mortality risk.",
            "relevant_doc_ids": ["d_vitd_cancer"],
        },
        {
            "query_id": "q_bones",
            "query": "Why is vitamin D important for bones?",
            "expected_answer": "Vitamin D aids calcium absorption, which is essential for bone health.",
            "relevant_doc_ids": ["d_vitd_bones"],
        },
        {
            "query_id": "q_exercise",
            "query": "How does exercise affect heart disease risk?",
            "expected_answer": "Regular exercise lowers cardiovascular disease risk.",
            "relevant_doc_ids": ["d_exercise"],
        },
        {
            "query_id": "q_cancer_diet",
            "query": "What diet reduces cancer risk?",
            "expected_answer": "Diets rich in vegetables are associated with lower cancer risk.",
            "relevant_doc_ids": ["d_cancer_diet", "d_beta_carotene"],
        },
        {
            "query_id": "q_aspirin",
            "query": "Can aspirin prevent colorectal cancer?",
            "expected_answer": "Low-dose aspirin is linked to reduced colorectal cancer incidence.",
            "relevant_doc_ids": ["d_aspirin"],
        },
        {
            "query_id": "q_sleep",
            "query": "How much sleep do adults need?",
            "expected_answer": "7 to 9 hours per night.",
            "relevant_doc_ids": ["d_sleep"],
        },
        {
            "query_id": "q_hydration",
            "query": "Why is hydration important?",
            "expected_answer": "It supports kidney function and cognition.",
            "relevant_doc_ids": ["d_water"],
        },
        {
            "query_id": "q_salt",
            "query": "How does sodium intake affect blood pressure?",
            "expected_answer": "High sodium diets elevate blood pressure.",
            "relevant_doc_ids": ["d_salt"],
        },
        {
            "query_id": "q_fail",
            "query": "This query will deliberately fail during retrieval.",
            "expected_answer": "n/a",
            "relevant_doc_ids": ["d_sugar"],
        },
    ]
    DATA_PATH.write_text(json.dumps(dataset, indent=2), encoding="utf-8")


def main() -> None:
    _ensure_dataset()

    dataset = load_custom(DATA_PATH)
    print(f"Loaded {len(dataset)} samples from {DATA_PATH.name}")

    pipeline = FlakyRetriever(
        ToyKeywordRetriever(CORPUS),
        fail_queries={"This query will deliberately fail during retrieval."},
    )

    metrics = [
        RecallAtK(k=3),
        RecallAtK(k=5),
        PrecisionAtK(k=3),
        MRR(k=5),
        NDCGAtK(k=5),
        MAPAtK(k=5),
    ]

    report = Evaluator().run(
        pipeline=pipeline,
        dataset=dataset,
        metrics=metrics,
        dataset_name="toy-health-facts",
    )

    out_path = JSONReporter().write(report, OUTPUT_PATH)
    html_path = HTMLReporter().write(report, HTML_OUTPUT_PATH)

    print(f"Wrote {out_path}")
    print(f"Wrote {html_path}")
    print()
    print("Run metadata:")
    print(f"  dataset     : {report.metadata.dataset_name}")
    print(f"  samples     : {report.metadata.num_samples}")
    print(f"  failures    : {report.metadata.num_failed}")
    print(f"  retrieval_k : {report.metadata.retrieval_k}")
    print()
    print("Aggregate metrics:")
    for m in report.metrics:
        print(f"  {m.name:<14} {m.aggregate:.3f}")


if __name__ == "__main__":
    main()
