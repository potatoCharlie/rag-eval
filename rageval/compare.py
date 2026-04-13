"""Comparator — diff two ``EvalReport`` objects side-by-side.

The point of this module is to answer the single question every RAG engineer
asks every day: *"Did my change actually improve anything, and on which
queries?"* The comparator takes a **baseline** and a **candidate** report and
produces a structured diff you can serialize (JSON) or render (HTML).

Design notes
------------
- **Join key is metric name.** If a metric exists in one report but not the
  other, it's surfaced as ``only_in_baseline`` / ``only_in_candidate`` so you
  can't silently miss a dropped metric.
- **Per-query join is ``query_id``.** Queries present in only one side are
  reported in ``missing_in_*`` lists — typically this means the dataset shape
  changed, which is itself worth surfacing.
- **Delta sign convention**: ``candidate - baseline``. Positive = improvement
  (for every metric we ship; larger-is-better is the universal convention in
  retrieval and Likert LLM-judge scoring).
- **Sign buckets**: we classify per-query deltas into ``improved`` /
  ``regressed`` / ``flat`` using a small tolerance (``1e-9``) so floating-point
  noise doesn't get counted as real movement.

This module is pure data transformation — the actual HTML rendering for the
side-by-side view lives in ``rageval.report.html_reporter`` (future work) so
the comparator itself stays trivially testable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rageval.core.types import EvalReport, MetricResult

__all__ = [
    "Comparator",
    "CompareReport",
    "MetricDelta",
    "QueryDelta",
]


_EPSILON = 1e-9


# ======================================================================
# Output types
# ======================================================================
@dataclass
class QueryDelta:
    """Per-query delta for a single metric.

    ``baseline`` / ``candidate`` are ``None`` when that side did not score the
    query (e.g. the sample failed on one run but not the other).
    """

    query_id: str
    baseline: float | None
    candidate: float | None

    @property
    def delta(self) -> float | None:
        if self.baseline is None or self.candidate is None:
            return None
        return self.candidate - self.baseline


@dataclass
class MetricDelta:
    """Aggregate-level delta and per-query breakdown for one metric."""

    name: str
    baseline_aggregate: float
    candidate_aggregate: float
    per_query: list[QueryDelta] = field(default_factory=list)

    @property
    def aggregate_delta(self) -> float:
        return self.candidate_aggregate - self.baseline_aggregate

    @property
    def improved(self) -> list[QueryDelta]:
        return [q for q in self.per_query if _is_improved(q.delta)]

    @property
    def regressed(self) -> list[QueryDelta]:
        return [q for q in self.per_query if _is_regressed(q.delta)]

    @property
    def flat(self) -> list[QueryDelta]:
        return [q for q in self.per_query if _is_flat(q.delta)]


@dataclass
class CompareReport:
    """Structured diff between two ``EvalReport`` runs.

    Consumed by both a JSON serializer and the HTML side-by-side view.
    """

    baseline_dataset: str
    candidate_dataset: str
    baseline_timestamp: str
    candidate_timestamp: str
    metric_deltas: list[MetricDelta]
    only_in_baseline: list[str] = field(default_factory=list)
    only_in_candidate: list[str] = field(default_factory=list)
    missing_in_baseline: list[str] = field(default_factory=list)
    missing_in_candidate: list[str] = field(default_factory=list)

    @property
    def summary(self) -> dict[str, float]:
        """Aggregate delta per metric name — the headline numbers."""
        return {m.name: m.aggregate_delta for m in self.metric_deltas}


# ======================================================================
# Comparator
# ======================================================================
class Comparator:
    """Produce a ``CompareReport`` from two ``EvalReport`` objects.

    Stateless — kept as a class for parity with the reporter API and so a
    future configuration knob (e.g. tolerance, query-id namespacing) has an
    obvious place to live.
    """

    def diff(self, baseline: EvalReport, candidate: EvalReport) -> CompareReport:
        base_metrics = {m.name: m for m in baseline.metrics}
        cand_metrics = {m.name: m for m in candidate.metrics}

        shared = sorted(base_metrics.keys() & cand_metrics.keys())
        only_baseline = sorted(base_metrics.keys() - cand_metrics.keys())
        only_candidate = sorted(cand_metrics.keys() - base_metrics.keys())

        metric_deltas = [
            _metric_delta(base_metrics[name], cand_metrics[name]) for name in shared
        ]

        base_qids = {r.sample.query_id for r in baseline.results}
        cand_qids = {r.sample.query_id for r in candidate.results}
        missing_in_baseline = sorted(cand_qids - base_qids)
        missing_in_candidate = sorted(base_qids - cand_qids)

        return CompareReport(
            baseline_dataset=baseline.metadata.dataset_name,
            candidate_dataset=candidate.metadata.dataset_name,
            baseline_timestamp=baseline.metadata.timestamp,
            candidate_timestamp=candidate.metadata.timestamp,
            metric_deltas=metric_deltas,
            only_in_baseline=only_baseline,
            only_in_candidate=only_candidate,
            missing_in_baseline=missing_in_baseline,
            missing_in_candidate=missing_in_candidate,
        )


# ======================================================================
# Helpers
# ======================================================================
def _metric_delta(base: MetricResult, cand: MetricResult) -> MetricDelta:
    base_scores = {p.query_id: p.score for p in base.per_query}
    cand_scores = {p.query_id: p.score for p in cand.per_query}
    all_qids = sorted(base_scores.keys() | cand_scores.keys())
    per_query = [
        QueryDelta(
            query_id=qid,
            baseline=base_scores.get(qid),
            candidate=cand_scores.get(qid),
        )
        for qid in all_qids
    ]
    return MetricDelta(
        name=base.name,
        baseline_aggregate=base.aggregate,
        candidate_aggregate=cand.aggregate,
        per_query=per_query,
    )


def _is_improved(delta: float | None) -> bool:
    return delta is not None and delta > _EPSILON


def _is_regressed(delta: float | None) -> bool:
    return delta is not None and delta < -_EPSILON


def _is_flat(delta: float | None) -> bool:
    return delta is not None and -_EPSILON <= delta <= _EPSILON
