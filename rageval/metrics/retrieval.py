"""Retrieval quality metrics: Recall@K, Precision@K, MRR, NDCG@K, MAP@K.

Filtering rules (shared by all three):

- Skip any result where ``error_stage == ErrorStage.RETRIEVE``. Retrieval
  never produced any documents, so the sample contributes nothing.
- INCLUDE results where ``error_stage == ErrorStage.GENERATE``. Retrieval
  succeeded and produced ``retrieved_docs``; only the downstream generation
  failed. Retrieval metrics should still score those docs.

Each metric truncates ``retrieved_docs`` to its own ``k`` even if the
evaluator fetched more (e.g. the evaluator fetches the max ``k`` across
all metrics so that ``RecallAtK(k=10)`` and ``RecallAtK(k=5)`` can coexist
in the same run).
"""

from __future__ import annotations

import math
from statistics import mean

from rageval.core.types import (
    ErrorStage,
    EvalResult,
    MetricResult,
    PerQueryScore,
)

__all__ = ["MAPAtK", "MRR", "NDCGAtK", "PrecisionAtK", "RecallAtK"]


def _include(result: EvalResult) -> bool:
    """Retrieval metrics include everything except outright retrieval failures."""
    return result.error_stage is not ErrorStage.RETRIEVE


def _retrieved_ids(result: EvalResult, k: int) -> list[str]:
    return [doc.id for doc in result.retrieved_docs[:k]]


class RecallAtK:
    """Recall@K = |retrieved[:k] ∩ relevant| / |relevant|.

    Returns 0.0 for samples with no ground-truth relevant docs (there is
    nothing to recall, so including them in the mean would be misleading —
    we score them as 0 rather than skipping them, to stay consistent with
    how users interpret recall on BEIR-style datasets).
    """

    def __init__(self, k: int) -> None:
        if k <= 0:
            raise ValueError(f"RecallAtK requires k > 0, got {k}")
        self.k = k

    @property
    def name(self) -> str:
        return f"recall@{self.k}"

    def compute(self, results: list[EvalResult]) -> MetricResult:
        per_query: list[PerQueryScore] = []
        for result in results:
            if not _include(result):
                continue
            relevant = result.sample.relevant_doc_ids
            if not relevant:
                score = 0.0
            else:
                # Use set intersection — a pipeline returning the same relevant
                # doc twice must not inflate recall above 1.0. This matches
                # spec §3.5's |retrieved[:k] ∩ relevant| notation.
                retrieved_ids = set(_retrieved_ids(result, self.k))
                hit = len(retrieved_ids & relevant)
                score = hit / len(relevant)
            per_query.append(PerQueryScore(query_id=result.sample.query_id, score=score))
        aggregate = mean(p.score for p in per_query) if per_query else 0.0
        return MetricResult(name=self.name, aggregate=aggregate, per_query=per_query)


class PrecisionAtK:
    """Precision@K = |retrieved[:k] ∩ relevant| / k."""

    def __init__(self, k: int) -> None:
        if k <= 0:
            raise ValueError(f"PrecisionAtK requires k > 0, got {k}")
        self.k = k

    @property
    def name(self) -> str:
        return f"precision@{self.k}"

    def compute(self, results: list[EvalResult]) -> MetricResult:
        per_query: list[PerQueryScore] = []
        for result in results:
            if not _include(result):
                continue
            relevant = result.sample.relevant_doc_ids
            # Set intersection — duplicates in retrieved_docs must not double-count.
            retrieved_ids = set(_retrieved_ids(result, self.k))
            hit = len(retrieved_ids & relevant)
            score = hit / self.k
            per_query.append(PerQueryScore(query_id=result.sample.query_id, score=score))
        aggregate = mean(p.score for p in per_query) if per_query else 0.0
        return MetricResult(name=self.name, aggregate=aggregate, per_query=per_query)


class MRR:
    """Mean Reciprocal Rank at ``k``.

    For each query, score = 1 / rank_of_first_relevant_doc (1-indexed) if any
    of the first ``k`` retrieved docs are relevant, else 0. The aggregate is
    the mean across all included samples.
    """

    def __init__(self, k: int) -> None:
        if k <= 0:
            raise ValueError(f"MRR requires k > 0, got {k}")
        self.k = k

    @property
    def name(self) -> str:
        return f"mrr@{self.k}"

    def compute(self, results: list[EvalResult]) -> MetricResult:
        per_query: list[PerQueryScore] = []
        for result in results:
            if not _include(result):
                continue
            relevant = result.sample.relevant_doc_ids
            score = 0.0
            for rank, doc_id in enumerate(_retrieved_ids(result, self.k), start=1):
                if doc_id in relevant:
                    score = 1.0 / rank
                    break
            per_query.append(PerQueryScore(query_id=result.sample.query_id, score=score))
        aggregate = mean(p.score for p in per_query) if per_query else 0.0
        return MetricResult(name=self.name, aggregate=aggregate, per_query=per_query)


class NDCGAtK:
    """Normalized Discounted Cumulative Gain at ``k``.

    RAGEval stores ground truth as a set of relevant doc ids — we don't have
    graded relevance, so this computes NDCG under a **binary relevance**
    assumption: every doc in ``relevant_doc_ids`` has gain 1, everything
    else has gain 0.

    - ``DCG@k  = Σ_{i=1..k} rel_i / log2(i + 1)`` (1-indexed rank)
    - ``IDCG@k = DCG of the perfect ordering`` — i.e. as many 1s as possible
      at the top, clipped at ``min(k, |relevant|)``.
    - ``NDCG@k = DCG / IDCG``, or 0.0 when the query has no relevant docs
      (same convention as ``RecallAtK``).

    Duplicates in ``retrieved_docs`` are de-duplicated *by first occurrence*
    — a doc that appears twice in the ranked list is only credited once, at
    its earliest rank. This matches the common IR convention and keeps NDCG
    consistent with Recall/Precision which also dedupe.
    """

    def __init__(self, k: int) -> None:
        if k <= 0:
            raise ValueError(f"NDCGAtK requires k > 0, got {k}")
        self.k = k

    @property
    def name(self) -> str:
        return f"ndcg@{self.k}"

    def compute(self, results: list[EvalResult]) -> MetricResult:
        per_query: list[PerQueryScore] = []
        for result in results:
            if not _include(result):
                continue
            relevant = result.sample.relevant_doc_ids
            if not relevant:
                per_query.append(
                    PerQueryScore(query_id=result.sample.query_id, score=0.0)
                )
                continue

            # De-duplicate by first occurrence while preserving order.
            retrieved: list[str] = []
            seen: set[str] = set()
            for doc_id in _retrieved_ids(result, self.k):
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                retrieved.append(doc_id)

            dcg = 0.0
            for rank, doc_id in enumerate(retrieved, start=1):
                if doc_id in relevant:
                    dcg += 1.0 / math.log2(rank + 1)

            ideal_hits = min(self.k, len(relevant))
            idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
            score = dcg / idcg if idcg > 0 else 0.0
            per_query.append(PerQueryScore(query_id=result.sample.query_id, score=score))
        aggregate = mean(p.score for p in per_query) if per_query else 0.0
        return MetricResult(name=self.name, aggregate=aggregate, per_query=per_query)


class MAPAtK:
    """Mean Average Precision at ``k`` — classical IR metric.

    For each query, Average Precision is the mean of precision@i taken at
    every rank ``i`` where the retrieved doc is relevant:

        AP@k = (1 / min(k, |relevant|)) * Σ_{i where doc_i ∈ relevant} (precision@i)

    The normalization uses ``min(k, |relevant|)`` rather than ``|relevant|``
    so a query with 50 relevant docs doesn't get capped at AP ≤ k/|relevant|
    when scored at ``k=10``. This matches the convention in ``pytrec_eval``
    and the TREC community's ``map_cut`` metric.

    Duplicates in ``retrieved_docs`` are de-duplicated **by first occurrence**
    (same convention as ``NDCGAtK``) so a pipeline returning the same relevant
    doc twice is only credited once at its earliest rank.

    Returns 0.0 for samples with no ground-truth relevant docs (consistent
    with ``RecallAtK``).
    """

    def __init__(self, k: int) -> None:
        if k <= 0:
            raise ValueError(f"MAPAtK requires k > 0, got {k}")
        self.k = k

    @property
    def name(self) -> str:
        return f"map@{self.k}"

    def compute(self, results: list[EvalResult]) -> MetricResult:
        per_query: list[PerQueryScore] = []
        for result in results:
            if not _include(result):
                continue
            relevant = result.sample.relevant_doc_ids
            if not relevant:
                per_query.append(
                    PerQueryScore(query_id=result.sample.query_id, score=0.0)
                )
                continue

            # Dedupe by first occurrence so a duplicate relevant doc isn't
            # counted twice at a later (worse) rank.
            retrieved: list[str] = []
            seen: set[str] = set()
            for doc_id in _retrieved_ids(result, self.k):
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                retrieved.append(doc_id)

            hits = 0
            precision_sum = 0.0
            for rank, doc_id in enumerate(retrieved, start=1):
                if doc_id in relevant:
                    hits += 1
                    precision_sum += hits / rank
            denom = min(self.k, len(relevant))
            score = precision_sum / denom if denom > 0 else 0.0
            per_query.append(PerQueryScore(query_id=result.sample.query_id, score=score))
        aggregate = mean(p.score for p in per_query) if per_query else 0.0
        return MetricResult(name=self.name, aggregate=aggregate, per_query=per_query)
