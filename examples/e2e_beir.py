"""End-to-end BEIR example: scoring a tiny token-overlap retriever on SciFact.

Run from the project root::

    pip install 'rageval[beir]'
    python examples/e2e_beir.py

What this script does:

1. Loads the SciFact test split via ``rageval.datasets.load_beir`` (which wraps
   ``ir_datasets``). First run will download the corpus to ``~/.ir_datasets/``
   — a few hundred megabytes.
2. Builds a dead-simple token-overlap retriever over the full SciFact corpus.
   This is *not* a real retriever — it is a baseline that demonstrates the
   evaluation loop. A production setup would swap in BM25 or a bi-encoder.
3. Runs ``Evaluator.run`` with recall/precision/mrr/ndcg @ 10 and writes an
   HTML + JSON report to ``examples/output/beir_scifact.{html,json}``.

This example is deliberately slow-ish — scoring ~300 test queries against
5k+ corpus docs with the naive retriever below takes a few seconds. The point
is to prove the `[beir]` extra works end-to-end on a real public benchmark,
not to be a fast script. Keep your production retriever's ``retrieve`` fast
and this script becomes a real regression harness.

If you see ``ImportError: load_beir requires the 'ir-datasets' package``, run
``pip install 'rageval[beir]'`` first.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from rageval import Evaluator
from rageval.core.types import Document
from rageval.datasets import load_beir
from rageval.metrics import MAPAtK, MRR, NDCGAtK, PrecisionAtK, RecallAtK
from rageval.report import HTMLReporter, JSONReporter

HERE = Path(__file__).parent
OUTPUT_HTML = HERE / "output" / "beir_scifact.html"
OUTPUT_JSON = HERE / "output" / "beir_scifact.json"

DATASET = "scifact"


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in text.split() if len(t) > 2]


class TokenOverlapRetriever:
    """Toy retriever: score each corpus doc by shared tokens with the query.

    Uses a simple inverted-index shortcut for scanning, so first-call cost is
    a full pass over the corpus and subsequent calls are cheap enough for a
    few hundred test queries. This is still a baseline — expect recall@10 in
    the 0.2-0.4 range on SciFact, which is exactly the kind of number a real
    retriever should beat by a lot.
    """

    def __init__(self, dataset_name: str = DATASET) -> None:
        import ir_datasets  # type: ignore[import-not-found]

        # Load the corpus from the same ir_datasets id the loader uses so we
        # score against the right doc set.
        try:
            ds = ir_datasets.load(f"beir/{dataset_name}")
        except Exception:
            ds = ir_datasets.load(f"beir/{dataset_name}/test")

        self._docs: dict[str, str] = {}
        self._doc_tokens: dict[str, set[str]] = {}
        self._index: dict[str, set[str]] = {}
        for doc in ds.docs_iter():
            doc_id = str(doc.doc_id)
            text = getattr(doc, "text", None) or getattr(doc, "title", "") or ""
            if not text:
                continue
            self._docs[doc_id] = text
            toks = set(_tokens(text))
            self._doc_tokens[doc_id] = toks
            for t in toks:
                self._index.setdefault(t, set()).add(doc_id)

    def retrieve(self, query: str, k: int = 10) -> list[Document]:
        q_toks = set(_tokens(query))
        if not q_toks:
            return []
        # Candidate set: any doc that shares at least one token with the query.
        candidates: set[str] = set()
        for t in q_toks:
            if t in self._index:
                candidates.update(self._index[t])
        scored: Counter[str] = Counter()
        for doc_id in candidates:
            scored[doc_id] = len(q_toks & self._doc_tokens[doc_id])
        top = scored.most_common(k)
        return [Document(id=doc_id, content=self._docs[doc_id]) for doc_id, _ in top]


def main() -> int:
    try:
        samples = load_beir(DATASET, split="test")
    except ImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print("hint:  pip install 'rageval[beir]'", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"error: could not load {DATASET}: {exc}", file=sys.stderr)
        return 1

    # Drop samples with no qrels — BEIR occasionally has unjudged queries
    # and they would show up as flat zeros.
    samples = [s for s in samples if s.relevant_doc_ids]
    print(f"Loaded {len(samples)} judged test queries from beir/{DATASET}/test")

    print("Building token-overlap index over the SciFact corpus...")
    retriever = TokenOverlapRetriever(DATASET)
    print(f"Indexed {len(retriever._docs)} corpus documents")

    print("Running evaluator...")
    report = Evaluator().run(
        pipeline=retriever,
        dataset=samples,
        metrics=[
            RecallAtK(k=10),
            PrecisionAtK(k=10),
            MRR(k=10),
            NDCGAtK(k=10),
            MAPAtK(k=10),
        ],
        dataset_name=f"beir/{DATASET}",
    )

    HTMLReporter().write(report, OUTPUT_HTML)
    JSONReporter().write(report, OUTPUT_JSON)

    print()
    print(f"Wrote {OUTPUT_HTML}")
    print(f"Wrote {OUTPUT_JSON}")
    print()
    print("Aggregate metrics:")
    for m in report.metrics:
        print(f"  {m.name:<14} {m.aggregate:.3f}")

    if report.metadata.retrieve_latency is not None:
        r = report.metadata.retrieve_latency
        print(
            f"\nretrieve latency  mean {r.mean_ms:.1f}ms  "
            f"p50 {r.p50_ms:.1f}ms  p95 {r.p95_ms:.1f}ms  (n={r.count})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
