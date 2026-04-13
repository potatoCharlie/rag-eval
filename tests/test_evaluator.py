"""Tests for the Evaluator main loop."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from rageval import Evaluator
from rageval.core.types import (
    Document,
    EvalResult,
    EvalSample,
    ErrorStage,
    MetricResult,
    PerQueryScore,
)
from rageval.metrics.retrieval import MRR, PrecisionAtK, RecallAtK

from conftest import MockRAGPipeline, MockRetriever


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
class _CountingMetric:
    """Bare-minimum metric that just records how many results it saw."""

    def __init__(self, name: str = "noop") -> None:
        self._name = name
        self.received: list[EvalResult] | None = None

    @property
    def name(self) -> str:
        return self._name

    def compute(self, results):
        self.received = list(results)
        return MetricResult(name=self._name, aggregate=0.0, per_query=[])


class _BadNameMetric:
    name = "honest_name"

    def compute(self, results):
        return MetricResult(name="liar", aggregate=0.0, per_query=[])


# ----------------------------------------------------------------------
# Happy path / EvalResults
# ----------------------------------------------------------------------
def test_run_produces_expected_eval_results(mock_rag_pipeline, samples):
    ev = Evaluator()
    report = ev.run(
        pipeline=mock_rag_pipeline,
        dataset=samples,
        metrics=[RecallAtK(k=3)],
    )
    assert len(report.results) == len(samples)
    for sample, result in zip(samples, report.results):
        assert result.sample is sample
        assert result.error is None
        assert result.generated_answer is not None
        assert result.retrieved_docs


def test_input_samples_not_mutated(mock_rag_pipeline, samples):
    snapshot = [
        (s.query_id, s.query, s.expected_answer, frozenset(s.relevant_doc_ids))
        for s in samples
    ]
    Evaluator().run(
        pipeline=mock_rag_pipeline, dataset=samples, metrics=[RecallAtK(k=3)]
    )
    after = [
        (s.query_id, s.query, s.expected_answer, frozenset(s.relevant_doc_ids))
        for s in samples
    ]
    assert snapshot == after


# ----------------------------------------------------------------------
# pipeline_mode
# ----------------------------------------------------------------------
class TestPipelineMode:
    def test_auto_retriever_only_does_not_call_generate(self, mock_retriever, samples):
        report = Evaluator().run(
            pipeline=mock_retriever, dataset=samples, metrics=[RecallAtK(k=3)]
        )
        assert all(r.generated_answer is None for r in report.results)
        assert len(mock_retriever.calls) == len(samples)

    def test_auto_rag_calls_generate(self, mock_rag_pipeline, samples):
        report = Evaluator().run(
            pipeline=mock_rag_pipeline, dataset=samples, metrics=[RecallAtK(k=3)]
        )
        assert all(r.generated_answer is not None for r in report.results)
        assert len(mock_rag_pipeline.generate_calls) == len(samples)

    def test_explicit_retriever_mode_skips_generate_even_if_method_present(
        self, mock_rag_pipeline, samples
    ):
        report = Evaluator().run(
            pipeline=mock_rag_pipeline,
            dataset=samples,
            metrics=[RecallAtK(k=3)],
            pipeline_mode="retriever",
        )
        assert mock_rag_pipeline.generate_calls == []
        assert all(r.generated_answer is None for r in report.results)

    def test_explicit_rag_mode_on_rag_pipeline_works(self, mock_rag_pipeline, samples):
        report = Evaluator().run(
            pipeline=mock_rag_pipeline,
            dataset=samples,
            metrics=[RecallAtK(k=3)],
            pipeline_mode="rag",
        )
        assert len(mock_rag_pipeline.generate_calls) == len(samples)
        assert all(r.generated_answer is not None for r in report.results)

    def test_explicit_rag_mode_on_retriever_only_raises(self, mock_retriever, samples):
        with pytest.raises(TypeError):
            Evaluator().run(
                pipeline=mock_retriever,
                dataset=samples,
                metrics=[RecallAtK(k=3)],
                pipeline_mode="rag",
            )

    def test_unknown_pipeline_mode_raises(self, mock_retriever, samples):
        with pytest.raises(ValueError):
            Evaluator().run(
                pipeline=mock_retriever,
                dataset=samples,
                metrics=[RecallAtK(k=3)],
                pipeline_mode="weird",  # type: ignore[arg-type]
            )


# ----------------------------------------------------------------------
# k resolution / validation
# ----------------------------------------------------------------------
class TestKHandling:
    def test_k_auto_derives_max_metric_k(self, mock_retriever, samples):
        report = Evaluator().run(
            pipeline=mock_retriever,
            dataset=samples,
            metrics=[RecallAtK(k=2), RecallAtK(k=5), MRR(k=3)],
        )
        assert report.metadata.retrieval_k == 5
        # The pipeline must have been called with k=5
        assert all(call_k == 5 for _, call_k in mock_retriever.calls)

    def test_k_default_when_no_metric_has_k(self, mock_retriever, samples):
        metric = _CountingMetric()
        report = Evaluator().run(
            pipeline=mock_retriever, dataset=samples, metrics=[metric]
        )
        assert report.metadata.retrieval_k == 5

    def test_explicit_k_used(self, mock_retriever, samples):
        report = Evaluator().run(
            pipeline=mock_retriever,
            dataset=samples,
            metrics=[RecallAtK(k=2)],
            k=4,
        )
        assert report.metadata.retrieval_k == 4
        assert all(call_k == 4 for _, call_k in mock_retriever.calls)

    def test_k_too_small_raises(self, mock_retriever, samples):
        with pytest.raises(ValueError, match="less than the largest metric"):
            Evaluator().run(
                pipeline=mock_retriever,
                dataset=samples,
                metrics=[RecallAtK(k=10)],
                k=5,
            )

    def test_non_positive_k_raises(self, mock_retriever, samples):
        with pytest.raises(ValueError):
            Evaluator().run(
                pipeline=mock_retriever,
                dataset=samples,
                metrics=[RecallAtK(k=2)],
                k=0,
            )


# ----------------------------------------------------------------------
# Metric validation
# ----------------------------------------------------------------------
def test_metric_name_uniqueness(mock_retriever, samples):
    with pytest.raises(ValueError, match="Duplicate metric name"):
        Evaluator().run(
            pipeline=mock_retriever,
            dataset=samples,
            metrics=[RecallAtK(k=5), RecallAtK(k=5)],
        )


def test_metric_returning_mismatched_name_raises(mock_retriever, samples):
    with pytest.raises(ValueError, match="does not match metric.name"):
        Evaluator().run(
            pipeline=mock_retriever,
            dataset=samples,
            metrics=[_BadNameMetric()],
        )


def test_empty_metrics_raises(mock_retriever, samples):
    with pytest.raises(ValueError):
        Evaluator().run(
            pipeline=mock_retriever, dataset=samples, metrics=[]
        )


# ----------------------------------------------------------------------
# Per-sample error isolation
# ----------------------------------------------------------------------
class TestPerSampleErrors:
    def test_retrieve_failure_isolated(self, samples, docs):
        pipe = MockRetriever(
            responses={
                samples[0].query: [docs["d1"]],
                samples[2].query: [docs["d3"]],
                samples[3].query: [docs["d5"]],
            },
            raise_on={samples[1].query},
        )
        report = Evaluator().run(
            pipeline=pipe, dataset=samples, metrics=[RecallAtK(k=3)]
        )
        bad = report.results[1]
        assert bad.error is not None
        assert bad.error_stage is ErrorStage.RETRIEVE
        assert bad.retrieved_docs == []
        # Other samples succeeded
        assert report.results[0].error is None
        assert report.results[2].error is None
        assert report.metadata.num_failed == 1

    def test_generate_failure_keeps_retrieved_docs(self, samples, docs):
        pipe = MockRAGPipeline(
            responses={s.query: [docs["d1"], docs["d2"]] for s in samples},
            answers={s.query: "ok" for s in samples},
            raise_on_generate={samples[1].query},
        )
        report = Evaluator().run(
            pipeline=pipe, dataset=samples, metrics=[RecallAtK(k=3)]
        )
        bad = report.results[1]
        assert bad.error is not None
        assert bad.error_stage is ErrorStage.GENERATE
        # crucially: retrieved_docs is preserved
        assert [d.id for d in bad.retrieved_docs] == ["d1", "d2"]
        assert bad.generated_answer is None
        # Retrieval metric still scored this row (since retrieval succeeded)
        recall_result = report.metrics[0]
        scored_qids = {p.query_id for p in recall_result.per_query}
        assert samples[1].query_id in scored_qids
        assert report.metadata.num_failed == 1


# ----------------------------------------------------------------------
# Report metadata
# ----------------------------------------------------------------------
def test_report_metadata_counts(mock_rag_pipeline, samples):
    report = Evaluator().run(
        pipeline=mock_rag_pipeline,
        dataset=samples,
        metrics=[RecallAtK(k=3)],
        dataset_name="my-dataset",
    )
    assert report.metadata.dataset_name == "my-dataset"
    assert report.metadata.num_samples == len(samples)
    assert report.metadata.num_failed == 0
    assert report.metadata.retrieval_k == 3
    assert report.metadata.timestamp.endswith("Z")


def test_metric_receives_full_results_list(mock_retriever, samples):
    metric = _CountingMetric()
    Evaluator().run(pipeline=mock_retriever, dataset=samples, metrics=[metric])
    assert metric.received is not None
    assert len(metric.received) == len(samples)


# ----------------------------------------------------------------------
# Latency tracking
# ----------------------------------------------------------------------
class _SlowRetriever:
    """Retriever whose ``retrieve`` sleeps a fixed amount per call."""

    def __init__(self, sleep_s: float = 0.002) -> None:
        self.sleep_s = sleep_s

    def retrieve(self, query, k=5):
        import time as _t

        _t.sleep(self.sleep_s)
        return [Document(id="d1", content="x")]


class _SlowRAG(_SlowRetriever):
    def generate(self, query, docs):
        import time as _t

        _t.sleep(self.sleep_s)
        return "answer"


class _FlakyRetrieve:
    def retrieve(self, query, k=5):
        raise RuntimeError("boom")


class _FlakyGenerate:
    def retrieve(self, query, k=5):
        return [Document(id="d1", content="x")]

    def generate(self, query, docs):
        raise RuntimeError("no gen")


class TestLatencyTracking:
    def test_success_rows_have_retrieve_latency(self, samples):
        report = Evaluator().run(
            pipeline=_SlowRetriever(sleep_s=0.001),
            dataset=samples[:2],
            metrics=[RecallAtK(k=3)],
        )
        for r in report.results:
            assert r.retrieve_latency_ms is not None
            assert r.retrieve_latency_ms >= 1.0  # slept 1ms
            assert r.generate_latency_ms is None

    def test_rag_rows_have_both_latencies(self, samples):
        report = Evaluator().run(
            pipeline=_SlowRAG(sleep_s=0.001),
            dataset=samples[:2],
            metrics=[RecallAtK(k=3)],
        )
        for r in report.results:
            assert r.retrieve_latency_ms is not None
            assert r.generate_latency_ms is not None

    def test_retrieve_error_still_records_latency(self, samples):
        report = Evaluator().run(
            pipeline=_FlakyRetrieve(),
            dataset=samples[:1],
            metrics=[RecallAtK(k=3)],
        )
        r = report.results[0]
        assert r.error_stage is ErrorStage.RETRIEVE
        assert r.retrieve_latency_ms is not None
        assert r.generate_latency_ms is None

    def test_generate_error_records_both_latencies(self, samples):
        report = Evaluator().run(
            pipeline=_FlakyGenerate(),
            dataset=samples[:1],
            metrics=[RecallAtK(k=3)],
        )
        r = report.results[0]
        assert r.error_stage is ErrorStage.GENERATE
        assert r.retrieve_latency_ms is not None
        assert r.generate_latency_ms is not None

    def test_metadata_latency_stats_populated(self, samples):
        report = Evaluator().run(
            pipeline=_SlowRAG(sleep_s=0.001),
            dataset=samples,
            metrics=[RecallAtK(k=3)],
        )
        rs = report.metadata.retrieve_latency
        gs = report.metadata.generate_latency
        assert rs is not None and gs is not None
        assert rs.count == len(samples)
        assert gs.count == len(samples)
        assert rs.p95_ms >= rs.p50_ms >= rs.min_ms
        assert rs.max_ms >= rs.mean_ms

    def test_latency_stats_none_when_no_samples_contributed(self, samples):
        # Retriever-only pipeline → generate_latency is None across the board.
        report = Evaluator().run(
            pipeline=_SlowRetriever(sleep_s=0.0),
            dataset=samples,
            metrics=[RecallAtK(k=3)],
        )
        assert report.metadata.retrieve_latency is not None
        assert report.metadata.generate_latency is None
