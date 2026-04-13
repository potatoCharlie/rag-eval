"""Tests for the JSON reporter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rageval.core.types import (
    Document,
    EvalMetadata,
    EvalReport,
    EvalResult,
    EvalSample,
    ErrorStage,
    LatencyStats,
    MetricResult,
    PerQueryScore,
)
from rageval.report.json_reporter import JSONReporter, load_json_report


def _make_report() -> EvalReport:
    samples = [
        EvalSample(query_id="q1", query="success query", expected_answer="A", relevant_doc_ids=frozenset({"d1"})),
        EvalSample(query_id="q2", query="error query", expected_answer="B", relevant_doc_ids=frozenset({"d2"})),
        EvalSample(query_id="q3", query="partial query", expected_answer="C", relevant_doc_ids=frozenset({"d3"})),
    ]
    results = [
        EvalResult(
            sample=samples[0],
            retrieved_docs=[Document(id="d1", content="x"), Document(id="d9", content="y")],
            generated_answer="generated A",
        ),
        EvalResult(
            sample=samples[1],
            retrieved_docs=[],
            error="boom",
            error_stage=ErrorStage.RETRIEVE,
        ),
        EvalResult(
            sample=samples[2],
            retrieved_docs=[Document(id="d3", content="z")],
            generated_answer=None,
            error="gen failed",
            error_stage=ErrorStage.GENERATE,
        ),
    ]
    metrics = [
        MetricResult(
            name="recall@5",
            aggregate=0.75,
            per_query=[
                PerQueryScore(query_id="q1", score=1.0),
                PerQueryScore(query_id="q3", score=0.5),
            ],
        ),
        MetricResult(
            name="answer_quality",
            aggregate=4.0,
            per_query=[PerQueryScore(query_id="q1", score=4.0)],
        ),
    ]
    metadata = EvalMetadata(
        timestamp="2026-04-03T12:00:00Z",
        dataset_name="testset",
        num_samples=3,
        num_failed=2,
        retrieval_k=5,
    )
    return EvalReport(metadata=metadata, metrics=metrics, results=results)


# ----------------------------------------------------------------------
# Schema
# ----------------------------------------------------------------------
class TestSchema:
    def test_top_level_keys(self):
        d = JSONReporter().to_dict(_make_report())
        assert set(d.keys()) == {"metadata", "aggregate", "per_query"}

    def test_metadata_fields(self):
        d = JSONReporter().to_dict(_make_report())
        meta = d["metadata"]
        assert meta == {
            "timestamp": "2026-04-03T12:00:00Z",
            "dataset_name": "testset",
            "num_samples": 3,
            "num_failed": 2,
            "retrieval_k": 5,
        }

    def test_aggregate_one_key_per_metric(self):
        d = JSONReporter().to_dict(_make_report())
        assert d["aggregate"] == {"recall@5": 0.75, "answer_quality": 4.0}

    def test_per_query_length_matches_results(self):
        d = JSONReporter().to_dict(_make_report())
        assert len(d["per_query"]) == 3


# ----------------------------------------------------------------------
# Status derivation
# ----------------------------------------------------------------------
class TestStatusDerivation:
    def test_success_row(self):
        d = JSONReporter().to_dict(_make_report())
        row = d["per_query"][0]
        assert row["query_id"] == "q1"
        assert row["status"] == "success"
        assert row["metrics"] == {"recall@5": 1.0, "answer_quality": 4.0}
        assert row["retrieved_doc_ids"] == ["d1", "d9"]
        assert row["generated_answer"] == "generated A"
        assert "error" not in row

    def test_error_row(self):
        d = JSONReporter().to_dict(_make_report())
        row = d["per_query"][1]
        assert row["query_id"] == "q2"
        assert row["status"] == "error"
        assert row["metrics"] == {}
        assert row["error"] == "boom"
        assert row["error_stage"] == "retrieve"
        assert "retrieved_doc_ids" not in row
        assert "generated_answer" not in row

    def test_partial_row(self):
        d = JSONReporter().to_dict(_make_report())
        row = d["per_query"][2]
        assert row["query_id"] == "q3"
        assert row["status"] == "partial"
        # retrieval metric should be present, answer metric absent
        assert row["metrics"] == {"recall@5": 0.5}
        assert "answer_quality" not in row["metrics"]
        assert row["error"] == "gen failed"
        assert row["error_stage"] == "generate"
        assert row["retrieved_doc_ids"] == ["d3"]
        assert "generated_answer" not in row


# ----------------------------------------------------------------------
# Serialization / write
# ----------------------------------------------------------------------
class TestWrite:
    def test_to_json_is_valid_json(self):
        s = JSONReporter().to_json(_make_report())
        parsed = json.loads(s)
        assert parsed["metadata"]["dataset_name"] == "testset"

    def test_write_creates_parent_dirs(self, tmp_path):
        target = tmp_path / "nested" / "deep" / "out.json"
        result_path = JSONReporter().write(_make_report(), target)
        assert result_path == target
        assert target.exists()
        with target.open() as fh:
            data = json.load(fh)
        assert data["metadata"]["num_samples"] == 3

    def test_indent_none(self):
        s = JSONReporter(indent=None).to_json(_make_report())
        # No indent => no newlines in the body
        assert "\n" not in s


# ----------------------------------------------------------------------
# Edge cases
# ----------------------------------------------------------------------
def test_error_with_no_stage_treated_as_error_status():
    sample = EvalSample(query_id="q1", query="x")
    result = EvalResult(sample=sample, error="weird", error_stage=None)
    report = EvalReport(
        metadata=EvalMetadata("t", "ds", 1, 1, 5),
        metrics=[],
        results=[result],
    )
    d = JSONReporter().to_dict(report)
    row = d["per_query"][0]
    assert row["status"] == "error"
    assert row["error_stage"] is None


# ----------------------------------------------------------------------
# load_json_report — inverse of JSONReporter.write
# ----------------------------------------------------------------------
class TestLoadJsonReport:
    def test_round_trips_metadata_and_metrics(self, tmp_path: Path):
        original = _make_report()
        out = tmp_path / "report.json"
        JSONReporter().write(original, out)

        loaded = load_json_report(out)
        assert loaded.metadata.dataset_name == original.metadata.dataset_name
        assert loaded.metadata.num_samples == original.metadata.num_samples
        assert loaded.metadata.num_failed == original.metadata.num_failed
        assert loaded.metadata.retrieval_k == original.metadata.retrieval_k
        assert [m.name for m in loaded.metrics] == [m.name for m in original.metrics]
        for orig_m, loaded_m in zip(original.metrics, loaded.metrics):
            assert loaded_m.aggregate == pytest.approx(orig_m.aggregate)
            # per_query only contains rows that were actually scored
            assert {p.query_id for p in loaded_m.per_query} == {
                p.query_id for p in orig_m.per_query
            }

    def test_round_trips_error_stages(self, tmp_path: Path):
        original = _make_report()
        out = tmp_path / "report.json"
        JSONReporter().write(original, out)
        loaded = load_json_report(out)

        status_by_id = {r.sample.query_id: r.error_stage for r in loaded.results}
        # q1 succeeded, q2 was a RETRIEVE error, q3 was a GENERATE error (partial).
        assert status_by_id["q1"] is None
        assert status_by_id["q2"] is ErrorStage.RETRIEVE
        assert status_by_id["q3"] is ErrorStage.GENERATE

    def test_rejects_non_object(self, tmp_path: Path):
        p = tmp_path / "r.json"
        p.write_text(json.dumps([1, 2, 3]))
        with pytest.raises(ValueError, match="must be a JSON object"):
            load_json_report(p)

    def test_rejects_missing_keys(self, tmp_path: Path):
        p = tmp_path / "r.json"
        p.write_text(json.dumps({"metadata": {}}))
        with pytest.raises(ValueError, match="missing required keys"):
            load_json_report(p)

    def test_rejects_non_object_aggregate(self, tmp_path: Path):
        p = tmp_path / "r.json"
        p.write_text(
            json.dumps(
                {
                    "metadata": {
                        "timestamp": "t",
                        "dataset_name": "d",
                        "num_samples": 0,
                        "num_failed": 0,
                        "retrieval_k": 5,
                    },
                    "aggregate": [1, 2],
                    "per_query": [],
                }
            )
        )
        with pytest.raises(ValueError, match="'aggregate' must be an object"):
            load_json_report(p)

    def test_rejects_non_list_per_query(self, tmp_path: Path):
        p = tmp_path / "r.json"
        p.write_text(
            json.dumps(
                {
                    "metadata": {
                        "timestamp": "t",
                        "dataset_name": "d",
                        "num_samples": 0,
                        "num_failed": 0,
                        "retrieval_k": 5,
                    },
                    "aggregate": {},
                    "per_query": {},
                }
            )
        )
        with pytest.raises(ValueError, match="'per_query' must be an array"):
            load_json_report(p)

    def test_rejects_non_object_row(self, tmp_path: Path):
        p = tmp_path / "r.json"
        p.write_text(
            json.dumps(
                {
                    "metadata": {
                        "timestamp": "t",
                        "dataset_name": "d",
                        "num_samples": 1,
                        "num_failed": 0,
                        "retrieval_k": 5,
                    },
                    "aggregate": {},
                    "per_query": ["not an object"],
                }
            )
        )
        with pytest.raises(ValueError, match="per_query' entry must be an object"):
            load_json_report(p)

    def test_tolerates_metric_in_row_not_in_aggregate(self, tmp_path: Path):
        # A forgiving loader: if a per_query row mentions a metric that's not
        # in the top-level aggregate dict, synthesize the bucket rather than
        # failing. This makes the loader robust to hand-written or partial
        # JSON files.
        p = tmp_path / "r.json"
        p.write_text(
            json.dumps(
                {
                    "metadata": {
                        "timestamp": "t",
                        "dataset_name": "d",
                        "num_samples": 1,
                        "num_failed": 0,
                        "retrieval_k": 5,
                    },
                    "aggregate": {"recall@5": 1.0},
                    "per_query": [
                        {
                            "query_id": "q1",
                            "query": "x",
                            "status": "success",
                            "metrics": {"recall@5": 1.0, "orphan@5": 0.5},
                        }
                    ],
                }
            )
        )
        loaded = load_json_report(p)
        names = {m.name for m in loaded.metrics}
        assert "recall@5" in names
        # orphan is not promoted to a MetricResult because it has no aggregate,
        # but the loader must not crash — it silently drops the orphan score.
        assert "orphan@5" not in names

    def test_latency_round_trips(self, tmp_path: Path):
        original = _make_report()
        # Inject latency into metadata + a couple of rows.
        original.metadata.retrieve_latency = LatencyStats(
            count=3, mean_ms=12.0, p50_ms=10.0, p95_ms=20.0, min_ms=5.0, max_ms=25.0
        )
        original.metadata.generate_latency = LatencyStats(
            count=1, mean_ms=50.0, p50_ms=50.0, p95_ms=50.0, min_ms=50.0, max_ms=50.0
        )
        original.results[0].retrieve_latency_ms = 10.0
        original.results[0].generate_latency_ms = 50.0
        original.results[2].retrieve_latency_ms = 25.0

        out = tmp_path / "latency.json"
        JSONReporter().write(original, out)
        data = json.loads(out.read_text())
        assert data["metadata"]["retrieve_latency"]["p95_ms"] == 20.0
        assert data["metadata"]["generate_latency"]["count"] == 1
        assert data["per_query"][0]["retrieve_latency_ms"] == 10.0
        assert data["per_query"][0]["generate_latency_ms"] == 50.0
        assert "generate_latency_ms" not in data["per_query"][2]

        loaded = load_json_report(out)
        assert loaded.metadata.retrieve_latency is not None
        assert loaded.metadata.retrieve_latency.p95_ms == 20.0
        assert loaded.metadata.generate_latency is not None
        assert loaded.metadata.generate_latency.count == 1
        assert loaded.results[0].retrieve_latency_ms == 10.0
        assert loaded.results[0].generate_latency_ms == 50.0
        assert loaded.results[2].retrieve_latency_ms == 25.0
        assert loaded.results[2].generate_latency_ms is None

    def test_missing_latency_stays_none(self, tmp_path: Path):
        original = _make_report()
        out = tmp_path / "nolat.json"
        JSONReporter().write(original, out)
        data = json.loads(out.read_text())
        assert "retrieve_latency" not in data["metadata"]
        loaded = load_json_report(out)
        assert loaded.metadata.retrieve_latency is None
        assert loaded.metadata.generate_latency is None

    def test_rejects_non_object_row_metrics(self, tmp_path: Path):
        p = tmp_path / "r.json"
        p.write_text(
            json.dumps(
                {
                    "metadata": {
                        "timestamp": "t",
                        "dataset_name": "d",
                        "num_samples": 1,
                        "num_failed": 0,
                        "retrieval_k": 5,
                    },
                    "aggregate": {},
                    "per_query": [
                        {"query_id": "q1", "query": "x", "metrics": [1, 2]}
                    ],
                }
            )
        )
        with pytest.raises(ValueError, match="non-object 'metrics'"):
            load_json_report(p)
