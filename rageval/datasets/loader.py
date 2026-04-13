"""Dataset loaders.

- ``load_custom`` reads a small JSON file into a ``list[EvalSample]``. Always
  available, no extra deps.
- ``load_beir`` wraps ``ir_datasets`` (optional dep). Raises ``ImportError``
  with install instructions if the package is missing — we do not fall back
  silently because BEIR evaluation without ``ir_datasets`` is meaningless.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from rageval.core.types import EvalSample

__all__ = ["load_beir", "load_custom"]

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Custom JSON loader
# ----------------------------------------------------------------------
def load_custom(path: str | Path) -> list[EvalSample]:
    """Load an EvalSample list from a JSON file.

    File schema::

        [
            {
                "query_id": "q1",              # optional; falls back to index
                "query": "...",
                "expected_answer": "...",       # optional
                "relevant_doc_ids": ["d1", ...]  # optional; defaults to []
            },
            ...
        ]

    A warning is logged for any row that has neither ``expected_answer`` nor
    ``relevant_doc_ids`` — such a row has no ground truth and cannot score
    against any metric.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Custom dataset not found: {source}")

    with source.open("r", encoding="utf-8") as fh:
        raw: Any = json.load(fh)

    if not isinstance(raw, list):
        raise ValueError(
            f"Custom dataset at {source} must be a JSON array, got {type(raw).__name__}"
        )

    samples: list[EvalSample] = []
    empty_ground_truth = 0
    seen_query_ids: set[str] = set()
    for idx, row in enumerate(raw):
        if not isinstance(row, dict):
            raise ValueError(
                f"Custom dataset row {idx} must be an object, got {type(row).__name__}"
            )
        query = row.get("query")
        if not isinstance(query, str):
            raise ValueError(f"Custom dataset row {idx} missing string 'query' field")

        query_id_raw = row.get("query_id")
        query_id = str(query_id_raw) if query_id_raw is not None else str(idx)
        if query_id in seen_query_ids:
            raise ValueError(
                f"Custom dataset has duplicate query_id {query_id!r} at row {idx}. "
                "Query IDs must be unique — they are used as join keys for "
                "per-query reporting."
            )
        seen_query_ids.add(query_id)

        expected_answer = row.get("expected_answer")
        if expected_answer is not None and not isinstance(expected_answer, str):
            raise ValueError(
                f"Custom dataset row {idx} has non-string expected_answer"
            )

        relevant_raw = row.get("relevant_doc_ids", [])
        if relevant_raw is None:
            relevant_raw = []
        if not isinstance(relevant_raw, list):
            raise ValueError(
                f"Custom dataset row {idx} relevant_doc_ids must be a list"
            )
        relevant_doc_ids = frozenset(str(doc_id) for doc_id in relevant_raw)

        if expected_answer is None and not relevant_doc_ids:
            empty_ground_truth += 1

        samples.append(
            EvalSample(
                query_id=query_id,
                query=query,
                expected_answer=expected_answer,
                relevant_doc_ids=relevant_doc_ids,
            )
        )

    if empty_ground_truth:
        logger.warning(
            "%d sample(s) in %s have neither expected_answer nor relevant_doc_ids; "
            "they will not contribute to any metric.",
            empty_ground_truth,
            source,
        )

    return samples


# ----------------------------------------------------------------------
# BEIR loader
# ----------------------------------------------------------------------
def load_beir(dataset_name: str, split: str = "test") -> list[EvalSample]:
    """Load a BEIR dataset via ``ir_datasets`` and convert to EvalSamples.

    ``dataset_name`` is an ir_datasets identifier or a BEIR shortcut. We first
    try the shortcut form (``beir/<name>/<split>`` — e.g. ``beir/scifact/test``),
    then fall back to using ``dataset_name`` directly so advanced users can
    pass any ir_datasets id without fighting our path-building.

    Raises
    ------
    ImportError
        If ``ir_datasets`` is not installed.
    ValueError
        If the dataset cannot be loaded.
    """
    try:
        import ir_datasets  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - trivially exercised by tests
        raise ImportError(
            "load_beir requires the 'ir-datasets' package. "
            "Install it with: pip install 'rageval[beir]'"
        ) from exc

    candidates = [f"beir/{dataset_name}/{split}", dataset_name]
    last_error: Exception | None = None
    dataset = None
    for candidate in candidates:
        try:
            dataset = ir_datasets.load(candidate)
            break
        except Exception as exc:  # noqa: BLE001 - ir_datasets raises KeyError/ValueError
            last_error = exc
            continue

    if dataset is None:
        raise ValueError(
            f"Could not load BEIR dataset {dataset_name!r} (split={split!r}): {last_error}"
        )

    return _ir_dataset_to_samples(dataset)


def _ir_dataset_to_samples(dataset: Any) -> list[EvalSample]:
    """Shared ir_datasets -> EvalSample conversion. Factored out for testing."""
    # Build qrels lookup: query_id -> set of relevant doc_ids (relevance > 0).
    qrels_by_query: dict[str, set[str]] = {}
    if dataset.has_qrels():
        for qrel in dataset.qrels_iter():
            if getattr(qrel, "relevance", 0) <= 0:
                continue
            qrels_by_query.setdefault(qrel.query_id, set()).add(qrel.doc_id)

    samples: list[EvalSample] = []
    for query in dataset.queries_iter():
        query_id = str(query.query_id)
        # BEIR query objects expose .text for the query string.
        query_text = getattr(query, "text", None) or getattr(query, "title", "")
        relevant = frozenset(qrels_by_query.get(query_id, set()))
        samples.append(
            EvalSample(
                query_id=query_id,
                query=query_text,
                expected_answer=None,  # BEIR is retrieval-only.
                relevant_doc_ids=relevant,
            )
        )

    return samples
