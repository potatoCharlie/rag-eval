"""Tests for HTMLReporter — single-file HTML output."""

from __future__ import annotations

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
from rageval.compare import Comparator
from rageval.report.html_reporter import (
    HTMLCompareReporter,
    HTMLReporter,
    _classify_metric,
    _render_metric_bar,
    _status_for_result,
)


# ----------------------------------------------------------------------
# Fixture: a small report exercising all three status kinds
# ----------------------------------------------------------------------
@pytest.fixture
def report() -> EvalReport:
    s1 = EvalSample(
        query_id="q1",
        query="what is alpha?",
        expected_answer="alpha",
        relevant_doc_ids=frozenset({"d1"}),
    )
    s2 = EvalSample(
        query_id="q2",
        query="bad retrieval",
        relevant_doc_ids=frozenset({"d2"}),
    )
    s3 = EvalSample(
        query_id="q3",
        query="bad generation",
        relevant_doc_ids=frozenset({"d3"}),
    )
    results = [
        EvalResult(
            sample=s1,
            retrieved_docs=[Document(id="d1", content="alpha")],
            generated_answer="alpha is first",
        ),
        EvalResult(
            sample=s2,
            retrieved_docs=[],
            error="boom",
            error_stage=ErrorStage.RETRIEVE,
        ),
        EvalResult(
            sample=s3,
            retrieved_docs=[Document(id="d3", content="gamma")],
            generated_answer=None,
            error="llm died",
            error_stage=ErrorStage.GENERATE,
        ),
    ]
    metrics = [
        MetricResult(
            name="recall@5",
            aggregate=0.666,
            per_query=[
                PerQueryScore(query_id="q1", score=1.0),
                PerQueryScore(query_id="q3", score=1.0),
            ],
        ),
        MetricResult(
            name="answer_quality",
            aggregate=4.25,
            per_query=[PerQueryScore(query_id="q1", score=5.0)],
        ),
    ]
    metadata = EvalMetadata(
        timestamp="2026-04-10T22:00:00Z",
        dataset_name="toy",
        num_samples=3,
        num_failed=2,
        retrieval_k=5,
    )
    return EvalReport(metadata=metadata, metrics=metrics, results=results)


# ----------------------------------------------------------------------
# to_html: structural smoke
# ----------------------------------------------------------------------
class TestToHtml:
    def test_is_single_self_contained_document(self, report):
        out = HTMLReporter().to_html(report)
        assert out.startswith("<!doctype html>")
        assert out.rstrip().endswith("</html>")
        # Fully inline: no external asset references.
        assert "<link" not in out
        assert "<script" not in out
        # CSS is inlined.
        assert "<style>" in out

    def test_includes_metadata(self, report):
        out = HTMLReporter().to_html(report)
        assert "toy" in out
        assert "2026-04-10T22:00:00Z" in out
        assert "samples" in out
        assert "retrieval_k" in out

    def test_includes_all_metric_cards(self, report):
        out = HTMLReporter().to_html(report)
        assert "recall@5" in out
        assert "answer_quality" in out
        assert "0.666" in out
        assert "4.25" in out

    def test_all_three_status_chips_present(self, report):
        out = HTMLReporter().to_html(report)
        assert 'class="chip success"' in out
        assert 'class="chip partial"' in out
        assert 'class="chip error"' in out

    def test_custom_title_override(self, report):
        out = HTMLReporter(title="My Demo").to_html(report)
        assert "<title>My Demo</title>" in out

    def test_empty_report_does_not_crash(self):
        metadata = EvalMetadata(
            timestamp="2026-04-10T22:00:00Z",
            dataset_name="empty",
            num_samples=0,
            num_failed=0,
            retrieval_k=5,
        )
        r = EvalReport(metadata=metadata, metrics=[], results=[])
        out = HTMLReporter().to_html(r)
        assert "no metrics" in out
        assert "No samples" in out

    def test_retrieval_metric_tone_mapping(self):
        good = MetricResult(name="recall@5", aggregate=0.9, per_query=[])
        mid = MetricResult(name="recall@5", aggregate=0.5, per_query=[])
        bad = MetricResult(name="recall@5", aggregate=0.1, per_query=[])
        assert _classify_metric(good)[0] == "good"
        assert _classify_metric(mid)[0] == "mid"
        assert _classify_metric(bad)[0] == "bad"

    def test_likert_metric_tone_mapping(self):
        good = MetricResult(name="answer_quality", aggregate=4.5, per_query=[])
        mid = MetricResult(name="answer_quality", aggregate=3.2, per_query=[])
        bad = MetricResult(name="answer_quality", aggregate=2.0, per_query=[])
        assert _classify_metric(good) == ("good", "4.50")
        assert _classify_metric(mid) == ("mid", "3.20")
        assert _classify_metric(bad) == ("bad", "2.00")


# ----------------------------------------------------------------------
# XSS safety — every user-controllable string must be HTML-escaped
# ----------------------------------------------------------------------
class TestXssSafety:
    def test_query_text_escaped(self):
        sample = EvalSample(
            query_id="q1",
            query="<script>alert('pwn')</script>",
            expected_answer="ok",
            relevant_doc_ids=frozenset({"d1"}),
        )
        result = EvalResult(
            sample=sample,
            retrieved_docs=[Document(id="d1", content="x")],
            generated_answer="ans",
        )
        report = EvalReport(
            metadata=EvalMetadata(
                timestamp="2026-04-10T22:00:00Z",
                dataset_name="xss",
                num_samples=1,
                num_failed=0,
                retrieval_k=5,
            ),
            metrics=[],
            results=[result],
        )
        out = HTMLReporter().to_html(report)
        assert "<script>alert" not in out
        assert "&lt;script&gt;alert" in out

    def test_error_message_escaped(self):
        sample = EvalSample(query_id="q1", query="x", relevant_doc_ids=frozenset({"d1"}))
        result = EvalResult(
            sample=sample,
            retrieved_docs=[],
            error="<img src=x onerror=alert(1)>",
            error_stage=ErrorStage.RETRIEVE,
        )
        report = EvalReport(
            metadata=EvalMetadata(
                timestamp="t",
                dataset_name="xss",
                num_samples=1,
                num_failed=1,
                retrieval_k=5,
            ),
            metrics=[],
            results=[result],
        )
        out = HTMLReporter().to_html(report)
        assert "<img src=x" not in out
        assert "&lt;img src=x" in out

    def test_dataset_name_escaped(self):
        report = EvalReport(
            metadata=EvalMetadata(
                timestamp="t",
                dataset_name="<b>evil</b>",
                num_samples=0,
                num_failed=0,
                retrieval_k=5,
            ),
            metrics=[],
            results=[],
        )
        out = HTMLReporter().to_html(report)
        assert "<b>evil</b>" not in out
        assert "&lt;b&gt;evil&lt;/b&gt;" in out

    def test_doc_id_escaped(self):
        sample = EvalSample(
            query_id="q1",
            query="x",
            relevant_doc_ids=frozenset({"<d1>"}),
        )
        result = EvalResult(
            sample=sample,
            retrieved_docs=[Document(id="<d1>", content="x")],
            generated_answer="a",
        )
        report = EvalReport(
            metadata=EvalMetadata(
                timestamp="t",
                dataset_name="x",
                num_samples=1,
                num_failed=0,
                retrieval_k=5,
            ),
            metrics=[],
            results=[result],
        )
        out = HTMLReporter().to_html(report)
        assert "<d1>" not in out.replace("<!doctype html>", "")
        assert "&lt;d1&gt;" in out


# ----------------------------------------------------------------------
# Status derivation
# ----------------------------------------------------------------------
class TestStatus:
    def test_success(self):
        r = EvalResult(sample=EvalSample(query_id="q", query="x"))
        assert _status_for_result(r) == "success"

    def test_retrieve_error(self):
        r = EvalResult(
            sample=EvalSample(query_id="q", query="x"),
            error="boom",
            error_stage=ErrorStage.RETRIEVE,
        )
        assert _status_for_result(r) == "error"

    def test_generate_error(self):
        r = EvalResult(
            sample=EvalSample(query_id="q", query="x"),
            error="boom",
            error_stage=ErrorStage.GENERATE,
        )
        assert _status_for_result(r) == "partial"

    def test_error_without_stage_is_error(self):
        r = EvalResult(sample=EvalSample(query_id="q", query="x"), error="boom")
        assert _status_for_result(r) == "error"


# ----------------------------------------------------------------------
# Metric bar rendering
# ----------------------------------------------------------------------
class TestMetricBar:
    def test_zero_one_fill(self):
        out = _render_metric_bar("recall@5", 0.5)
        assert "50.0%" in out
        assert "0.500" in out

    def test_likert_fill(self):
        # score 5 -> 100%
        out = _render_metric_bar("answer_quality", 5.0)
        assert "100.0%" in out
        assert "5.00" in out
        # score 1 -> 0%
        out2 = _render_metric_bar("answer_quality", 1.0)
        assert "0.0%" in out2

    def test_clamps_out_of_range(self):
        out = _render_metric_bar("recall@5", 1.8)
        assert "100.0%" in out
        out2 = _render_metric_bar("recall@5", -0.3)
        assert "0.0%" in out2


# ----------------------------------------------------------------------
# Latency surfacing
# ----------------------------------------------------------------------
class TestLatencyRendering:
    def test_hero_shows_retrieve_latency_when_present(self, report):
        report.metadata.retrieve_latency = LatencyStats(
            count=3, mean_ms=12.5, p50_ms=10.0, p95_ms=25.0, min_ms=5.0, max_ms=30.0
        )
        out = HTMLReporter().to_html(report)
        assert "retrieve p50/p95" in out
        assert "10.0ms" in out
        assert "25.0ms" in out

    def test_hero_shows_generate_latency_when_present(self, report):
        report.metadata.generate_latency = LatencyStats(
            count=1, mean_ms=100.0, p50_ms=100.0, p95_ms=100.0, min_ms=100.0, max_ms=100.0
        )
        out = HTMLReporter().to_html(report)
        assert "generate p50/p95" in out
        assert "100.0ms" in out

    def test_hero_omits_latency_when_absent(self, report):
        out = HTMLReporter().to_html(report)
        assert "retrieve p50/p95" not in out
        assert "generate p50/p95" not in out

    def test_per_query_rows_show_latency(self, report):
        report.results[0].retrieve_latency_ms = 7.5
        report.results[0].generate_latency_ms = 42.0
        out = HTMLReporter().to_html(report)
        assert "retrieve ms" in out
        assert "7.5" in out
        assert "generate ms" in out
        assert "42.0" in out


# ----------------------------------------------------------------------
# write()
# ----------------------------------------------------------------------
class TestWrite:
    def test_writes_file_and_creates_dirs(self, tmp_path: Path, report):
        target = tmp_path / "nested" / "deeper" / "report.html"
        out = HTMLReporter().write(report, target)
        assert out == target
        assert target.exists()
        text = target.read_text(encoding="utf-8")
        assert text.startswith("<!doctype html>")


# ----------------------------------------------------------------------
# HTMLCompareReporter
# ----------------------------------------------------------------------
def _build_eval_report(
    name: str,
    *,
    metric_name: str,
    scores: dict[str, float],
    aggregate: float,
    timestamp: str = "2026-04-10T22:00:00Z",
) -> EvalReport:
    results = [
        EvalResult(sample=EvalSample(query_id=qid, query=f"q{qid}"))
        for qid in scores
    ]
    return EvalReport(
        metadata=EvalMetadata(
            timestamp=timestamp,
            dataset_name=name,
            num_samples=len(scores),
            num_failed=0,
            retrieval_k=5,
        ),
        metrics=[
            MetricResult(
                name=metric_name,
                aggregate=aggregate,
                per_query=[PerQueryScore(qid, s) for qid, s in scores.items()],
            )
        ],
        results=results,
    )


@pytest.fixture
def compare_report():
    base = _build_eval_report(
        "v0",
        metric_name="recall@5",
        scores={"q_up": 0.2, "q_down": 0.9, "q_flat": 0.5},
        aggregate=0.533,
    )
    cand = _build_eval_report(
        "v1",
        metric_name="recall@5",
        scores={"q_up": 0.8, "q_down": 0.3, "q_flat": 0.5},
        aggregate=0.533,
    )
    return Comparator().diff(base, cand)


class TestHtmlCompareReporter:
    def test_structural_smoke(self, compare_report):
        out = HTMLCompareReporter().to_html(compare_report)
        assert out.startswith("<!doctype html>")
        assert out.rstrip().endswith("</html>")
        assert "<link" not in out
        assert "<script" not in out

    def test_headline_shows_both_sides(self, compare_report):
        out = HTMLCompareReporter().to_html(compare_report)
        assert "v0" in out
        assert "v1" in out
        assert "recall@5" in out

    def test_sign_buckets_rendered(self, compare_report):
        out = HTMLCompareReporter().to_html(compare_report)
        assert "q_up" in out
        assert "q_down" in out
        assert "q_flat" in out
        assert "improved" in out
        assert "regressed" in out
        assert "flat" in out

    def test_positive_delta_class(self):
        base = _build_eval_report(
            "v0",
            metric_name="recall@5",
            scores={"q1": 0.5},
            aggregate=0.5,
        )
        cand = _build_eval_report(
            "v1",
            metric_name="recall@5",
            scores={"q1": 0.9},
            aggregate=0.9,
        )
        report = Comparator().diff(base, cand)
        out = HTMLCompareReporter().to_html(report)
        assert 'class="delta up"' in out
        assert "+0.400" in out

    def test_negative_delta_class(self):
        base = _build_eval_report("v0", metric_name="recall@5", scores={"q1": 0.8}, aggregate=0.8)
        cand = _build_eval_report("v1", metric_name="recall@5", scores={"q1": 0.2}, aggregate=0.2)
        out = HTMLCompareReporter().to_html(Comparator().diff(base, cand))
        assert 'class="delta down"' in out
        assert "-0.600" in out

    def test_flat_delta_class(self):
        base = _build_eval_report("v0", metric_name="recall@5", scores={"q1": 0.5}, aggregate=0.5)
        cand = _build_eval_report("v1", metric_name="recall@5", scores={"q1": 0.5}, aggregate=0.5)
        out = HTMLCompareReporter().to_html(Comparator().diff(base, cand))
        assert 'class="delta flat"' in out

    def test_asymmetric_metrics_warning(self):
        base = _build_eval_report("v0", metric_name="dropped", scores={"q1": 0.5}, aggregate=0.5)
        cand = _build_eval_report("v1", metric_name="added", scores={"q1": 0.5}, aggregate=0.5)
        out = HTMLCompareReporter().to_html(Comparator().diff(base, cand))
        assert "metrics only in baseline" in out
        assert "dropped" in out
        assert "metrics only in candidate" in out
        assert "added" in out

    def test_escapes_metric_names(self):
        base = _build_eval_report(
            "v0", metric_name="<evil>", scores={"q1": 0.5}, aggregate=0.5
        )
        cand = _build_eval_report(
            "v1", metric_name="<evil>", scores={"q1": 0.7}, aggregate=0.7
        )
        out = HTMLCompareReporter().to_html(Comparator().diff(base, cand))
        assert "<evil>" not in out.replace("<!doctype html>", "")
        assert "&lt;evil&gt;" in out

    def test_custom_title(self, compare_report):
        out = HTMLCompareReporter(title="my diff").to_html(compare_report)
        assert "<title>my diff</title>" in out

    def test_answer_quality_uses_likert_formatting(self):
        base = _build_eval_report(
            "v0", metric_name="answer_quality", scores={"q1": 3.0}, aggregate=3.0
        )
        cand = _build_eval_report(
            "v1", metric_name="answer_quality", scores={"q1": 4.5}, aggregate=4.5
        )
        out = HTMLCompareReporter().to_html(Comparator().diff(base, cand))
        # Likert aggregate cards use 2dp
        assert "3.00" in out
        assert "4.50" in out

    def test_write_creates_file(self, tmp_path: Path, compare_report):
        target = tmp_path / "compare.html"
        out = HTMLCompareReporter().write(compare_report, target)
        assert out == target
        text = target.read_text(encoding="utf-8")
        assert text.startswith("<!doctype html>")

    def test_empty_compare_report(self, tmp_path: Path):
        base = _build_eval_report("v0", metric_name="x", scores={}, aggregate=0.0)
        cand = _build_eval_report("v1", metric_name="y", scores={}, aggregate=0.0)
        # Disjoint metric sets -> 0 shared metrics
        out = HTMLCompareReporter().to_html(Comparator().diff(base, cand))
        assert "no shared metrics" in out
