"""End-to-end compare example: baseline vs candidate retriever on the toy set.

Run from the project root::

    python examples/e2e_compare.py

Writes ``examples/output/compare.html`` and prints the aggregate deltas.

The "baseline" is a deliberately-weak retriever: it only considers long tokens
(>=5 chars), which makes it miss short-word queries. The "candidate" is the
full token-overlap retriever from ``e2e_mock``. Real retrievers are more
sophisticated, but the point here is to exercise the full comparator loop
with two reports that genuinely differ.
"""

from __future__ import annotations

from pathlib import Path

from examples.e2e_mock import CORPUS, ToyKeywordRetriever, _ensure_dataset, DATA_PATH

from rageval import Comparator, Evaluator
from rageval.core.types import Document
from rageval.datasets import load_custom
from rageval.metrics import MRR, NDCGAtK, PrecisionAtK, RecallAtK
from rageval.report import HTMLCompareReporter

HERE = Path(__file__).parent
OUTPUT_PATH = HERE / "output" / "compare.html"


def _long_tokens(text: str) -> set[str]:
    return {t.lower().strip("?.,") for t in text.split() if len(t.strip("?.,")) >= 8}


class WeakRetriever:
    """Baseline: only matches on tokens of 8+ characters. Misses lots of queries."""

    def __init__(self, corpus: dict[str, str]) -> None:
        self._docs = [Document(id=i, content=c) for i, c in corpus.items()]

    def retrieve(self, query: str, k: int = 5) -> list[Document]:
        query_tokens = _long_tokens(query)
        scored = [
            (len(query_tokens & _long_tokens(doc.content)), -i, doc)
            for i, doc in enumerate(self._docs)
        ]
        scored.sort(reverse=True)
        return [doc for _, _, doc in scored[:k]]


def main() -> None:
    _ensure_dataset()
    dataset = load_custom(DATA_PATH)

    # Drop the deliberate-failure row for a cleaner comparator demo.
    dataset = [s for s in dataset if s.query_id != "q_fail"]

    metrics = [
        RecallAtK(k=3),
        RecallAtK(k=5),
        PrecisionAtK(k=3),
        MRR(k=5),
        NDCGAtK(k=5),
    ]

    baseline_report = Evaluator().run(
        pipeline=WeakRetriever(CORPUS),
        dataset=dataset,
        metrics=metrics,
        dataset_name="weak-baseline",
    )
    candidate_report = Evaluator().run(
        pipeline=ToyKeywordRetriever(CORPUS),
        dataset=dataset,
        metrics=metrics,
        dataset_name="keyword-candidate",
    )

    diff = Comparator().diff(baseline_report, candidate_report)
    out = HTMLCompareReporter().write(diff, OUTPUT_PATH)
    print(f"Wrote {out}")
    print()
    print("Aggregate deltas (candidate - baseline):")
    for metric_delta in diff.metric_deltas:
        print(
            f"  {metric_delta.name:<14} "
            f"{metric_delta.baseline_aggregate:.3f} → "
            f"{metric_delta.candidate_aggregate:.3f} "
            f"({metric_delta.aggregate_delta:+.3f})"
        )


if __name__ == "__main__":
    main()
