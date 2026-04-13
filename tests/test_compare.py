"""Tests for the Comparator — diff between two EvalReports."""

from __future__ import annotations

import pytest

from rageval.compare import Comparator, MetricDelta, QueryDelta
from rageval.core.types import (
    EvalMetadata,
    EvalReport,
    EvalResult,
    EvalSample,
    MetricResult,
    PerQueryScore,
)


def _sample(qid: str) -> EvalSample:
    return EvalSample(query_id=qid, query=f"q{qid}")


def _report(
    name: str,
    *,
    metrics: list[MetricResult],
    query_ids: list[str],
    timestamp: str = "2026-04-10T22:00:00Z",
) -> EvalReport:
    results = [EvalResult(sample=_sample(qid)) for qid in query_ids]
    md = EvalMetadata(
        timestamp=timestamp,
        dataset_name=name,
        num_samples=len(query_ids),
        num_failed=0,
        retrieval_k=5,
    )
    return EvalReport(metadata=md, metrics=metrics, results=results)


# ----------------------------------------------------------------------
# Happy path
# ----------------------------------------------------------------------
class TestDiffHappyPath:
    def test_aggregate_delta_sign(self):
        base = _report(
            "v0",
            metrics=[
                MetricResult(
                    name="recall@5",
                    aggregate=0.6,
                    per_query=[
                        PerQueryScore("q1", 1.0),
                        PerQueryScore("q2", 0.0),
                        PerQueryScore("q3", 0.8),
                    ],
                )
            ],
            query_ids=["q1", "q2", "q3"],
        )
        cand = _report(
            "v1",
            metrics=[
                MetricResult(
                    name="recall@5",
                    aggregate=0.8,
                    per_query=[
                        PerQueryScore("q1", 1.0),
                        PerQueryScore("q2", 0.5),
                        PerQueryScore("q3", 0.9),
                    ],
                )
            ],
            query_ids=["q1", "q2", "q3"],
        )
        report = Comparator().diff(base, cand)
        assert pytest.approx(report.summary["recall@5"], abs=1e-9) == 0.2
        delta = report.metric_deltas[0]
        assert isinstance(delta, MetricDelta)
        assert delta.aggregate_delta == pytest.approx(0.2)

    def test_per_query_sign_buckets(self):
        base = _report(
            "v0",
            metrics=[
                MetricResult(
                    name="recall@5",
                    aggregate=0.5,
                    per_query=[
                        PerQueryScore("q_up", 0.2),
                        PerQueryScore("q_down", 0.9),
                        PerQueryScore("q_flat", 0.5),
                    ],
                )
            ],
            query_ids=["q_up", "q_down", "q_flat"],
        )
        cand = _report(
            "v1",
            metrics=[
                MetricResult(
                    name="recall@5",
                    aggregate=0.5,
                    per_query=[
                        PerQueryScore("q_up", 0.8),
                        PerQueryScore("q_down", 0.3),
                        PerQueryScore("q_flat", 0.5),
                    ],
                )
            ],
            query_ids=["q_up", "q_down", "q_flat"],
        )
        report = Comparator().diff(base, cand)
        delta = report.metric_deltas[0]
        assert [q.query_id for q in delta.improved] == ["q_up"]
        assert [q.query_id for q in delta.regressed] == ["q_down"]
        assert [q.query_id for q in delta.flat] == ["q_flat"]

    def test_per_query_deltas_join_by_query_id(self):
        # q2 is in baseline only, q3 is in candidate only
        base = _report(
            "v0",
            metrics=[
                MetricResult(
                    name="recall@5",
                    aggregate=0.5,
                    per_query=[
                        PerQueryScore("q1", 0.5),
                        PerQueryScore("q2", 0.5),
                    ],
                )
            ],
            query_ids=["q1", "q2"],
        )
        cand = _report(
            "v1",
            metrics=[
                MetricResult(
                    name="recall@5",
                    aggregate=0.6,
                    per_query=[
                        PerQueryScore("q1", 0.7),
                        PerQueryScore("q3", 0.5),
                    ],
                )
            ],
            query_ids=["q1", "q3"],
        )
        report = Comparator().diff(base, cand)
        delta = report.metric_deltas[0]
        assert [q.query_id for q in delta.per_query] == ["q1", "q2", "q3"]
        q_map = {q.query_id: q for q in delta.per_query}
        assert q_map["q1"].delta == pytest.approx(0.2)
        assert q_map["q2"].baseline == 0.5 and q_map["q2"].candidate is None
        assert q_map["q2"].delta is None
        assert q_map["q3"].baseline is None and q_map["q3"].candidate == 0.5
        assert q_map["q3"].delta is None

        # None-delta samples fall into none of the sign buckets.
        ids = {q.query_id for q in delta.improved + delta.regressed + delta.flat}
        assert "q2" not in ids and "q3" not in ids


# ----------------------------------------------------------------------
# Asymmetric metric sets
# ----------------------------------------------------------------------
class TestMetricAsymmetry:
    def test_only_in_baseline(self):
        base = _report(
            "v0",
            metrics=[
                MetricResult("recall@5", 0.5, [PerQueryScore("q1", 0.5)]),
                MetricResult("mrr@5", 0.4, [PerQueryScore("q1", 0.4)]),
            ],
            query_ids=["q1"],
        )
        cand = _report(
            "v1",
            metrics=[MetricResult("recall@5", 0.7, [PerQueryScore("q1", 0.7)])],
            query_ids=["q1"],
        )
        report = Comparator().diff(base, cand)
        assert report.only_in_baseline == ["mrr@5"]
        assert report.only_in_candidate == []
        assert [m.name for m in report.metric_deltas] == ["recall@5"]

    def test_only_in_candidate(self):
        base = _report(
            "v0",
            metrics=[MetricResult("recall@5", 0.5, [PerQueryScore("q1", 0.5)])],
            query_ids=["q1"],
        )
        cand = _report(
            "v1",
            metrics=[
                MetricResult("recall@5", 0.7, [PerQueryScore("q1", 0.7)]),
                MetricResult("answer_quality", 4.0, [PerQueryScore("q1", 4.0)]),
            ],
            query_ids=["q1"],
        )
        report = Comparator().diff(base, cand)
        assert report.only_in_candidate == ["answer_quality"]
        assert report.only_in_baseline == []

    def test_missing_query_id_tracking(self):
        base = _report(
            "v0",
            metrics=[MetricResult("recall@5", 0.5, [])],
            query_ids=["q1", "q2"],
        )
        cand = _report(
            "v1",
            metrics=[MetricResult("recall@5", 0.5, [])],
            query_ids=["q2", "q3"],
        )
        report = Comparator().diff(base, cand)
        assert report.missing_in_baseline == ["q3"]
        assert report.missing_in_candidate == ["q1"]


# ----------------------------------------------------------------------
# Edge cases
# ----------------------------------------------------------------------
class TestEdgeCases:
    def test_empty_metrics(self):
        base = _report("v0", metrics=[], query_ids=[])
        cand = _report("v1", metrics=[], query_ids=[])
        report = Comparator().diff(base, cand)
        assert report.metric_deltas == []
        assert report.summary == {}

    def test_tolerance_floors_fp_noise(self):
        base = _report(
            "v0",
            metrics=[
                MetricResult("recall@5", 0.5, [PerQueryScore("q1", 0.1 + 0.2)])
            ],
            query_ids=["q1"],
        )
        cand = _report(
            "v1",
            metrics=[MetricResult("recall@5", 0.5, [PerQueryScore("q1", 0.3)])],
            query_ids=["q1"],
        )
        report = Comparator().diff(base, cand)
        delta = report.metric_deltas[0]
        # 0.1 + 0.2 != 0.3 in floats, but it's well under 1e-9 — should be flat.
        assert [q.query_id for q in delta.flat] == ["q1"]

    def test_metadata_copied(self):
        base = _report("baseline-ds", metrics=[], query_ids=[], timestamp="2026-01-01T00:00:00Z")
        cand = _report(
            "candidate-ds", metrics=[], query_ids=[], timestamp="2026-02-01T00:00:00Z"
        )
        report = Comparator().diff(base, cand)
        assert report.baseline_dataset == "baseline-ds"
        assert report.candidate_dataset == "candidate-ds"
        assert report.baseline_timestamp == "2026-01-01T00:00:00Z"
        assert report.candidate_timestamp == "2026-02-01T00:00:00Z"


# ----------------------------------------------------------------------
# QueryDelta
# ----------------------------------------------------------------------
class TestQueryDelta:
    def test_delta_none_when_either_side_missing(self):
        assert QueryDelta("q1", None, 0.5).delta is None
        assert QueryDelta("q1", 0.5, None).delta is None
        assert QueryDelta("q1", None, None).delta is None

    def test_delta_sign(self):
        assert QueryDelta("q1", 0.2, 0.8).delta == pytest.approx(0.6)
        assert QueryDelta("q1", 0.8, 0.2).delta == pytest.approx(-0.6)
