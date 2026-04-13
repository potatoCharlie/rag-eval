"""The Evaluator — the main loop that turns (pipeline, dataset, metrics) into an EvalReport.

Responsibilities, in order:

1. Resolve ``k`` (retrieval depth): explicit > max metric ``k`` > default 5.
2. Validate that ``k >= max(metric.k)`` so a ``RecallAtK(k=10)`` run never
   silently gets only 5 docs.
3. Validate metric name uniqueness up front (fail fast, not silently).
4. Resolve ``pipeline_mode`` (auto / retriever / rag) — this decides whether
   ``pipeline.generate`` is called.
5. For each sample, run retrieve (+ optional generate), capturing per-sample
   errors with the correct ``ErrorStage`` rather than aborting the whole run.
6. Hand the full ``list[EvalResult]`` to every metric, verify the returned
   name matches the metric's own name, and assemble an ``EvalReport``.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Literal

from rageval.core.pipeline import RAGPipeline, RetrieverPipeline
from rageval.core.types import (
    EvalMetadata,
    EvalReport,
    EvalResult,
    EvalSample,
    ErrorStage,
    LatencyStats,
    Metric,
    MetricResult,
)

__all__ = ["Evaluator"]

logger = logging.getLogger(__name__)

PipelineMode = Literal["auto", "retriever", "rag"]

_DEFAULT_K = 5


class Evaluator:
    """Run a pipeline over a dataset and compute a set of metrics.

    The evaluator is stateless — you can re-use a single instance across
    many runs. All per-run state lives inside the returned ``EvalReport``.
    """

    def run(
        self,
        pipeline: RetrieverPipeline,
        dataset: list[EvalSample],
        metrics: list[Metric],
        k: int | None = None,
        pipeline_mode: PipelineMode = "auto",
        dataset_name: str = "unknown",
    ) -> EvalReport:
        if not metrics:
            raise ValueError("Evaluator.run requires at least one metric")

        self._validate_metric_names(metrics)
        resolved_k = self._resolve_k(k, metrics)
        call_generate = self._resolve_generate(pipeline, pipeline_mode)

        results: list[EvalResult] = []
        for sample in dataset:
            result = self._run_sample(pipeline, sample, resolved_k, call_generate)
            results.append(result)

        metric_results: list[MetricResult] = []
        for metric in metrics:
            metric_result = metric.compute(results)
            if metric_result.name != metric.name:
                raise ValueError(
                    f"Metric {type(metric).__name__} returned MetricResult.name="
                    f"{metric_result.name!r} which does not match metric.name={metric.name!r}"
                )
            metric_results.append(metric_result)

        metadata = EvalMetadata(
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            dataset_name=dataset_name,
            num_samples=len(dataset),
            num_failed=sum(1 for r in results if r.error is not None),
            retrieval_k=resolved_k,
            retrieve_latency=_latency_stats(
                [r.retrieve_latency_ms for r in results if r.retrieve_latency_ms is not None]
            ),
            generate_latency=_latency_stats(
                [r.generate_latency_ms for r in results if r.generate_latency_ms is not None]
            ),
        )

        return EvalReport(metadata=metadata, metrics=metric_results, results=results)

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_metric_names(metrics: list[Metric]) -> None:
        seen: set[str] = set()
        for metric in metrics:
            if metric.name in seen:
                raise ValueError(
                    f"Duplicate metric name {metric.name!r}. Every metric in a run "
                    "must have a unique name."
                )
            seen.add(metric.name)

    @staticmethod
    def _resolve_k(k: int | None, metrics: list[Metric]) -> int:
        metric_ks = [int(getattr(m, "k")) for m in metrics if hasattr(m, "k")]
        max_metric_k = max(metric_ks) if metric_ks else 0

        if k is None:
            if metric_ks:
                return max_metric_k
            return _DEFAULT_K

        if k <= 0:
            raise ValueError(f"Evaluator.run requires k > 0, got {k}")

        if metric_ks and k < max_metric_k:
            raise ValueError(
                f"Retrieval depth k={k} is less than the largest metric k "
                f"({max_metric_k}). This would silently truncate retrieved docs."
            )
        return k

    @staticmethod
    def _resolve_generate(pipeline: RetrieverPipeline, mode: PipelineMode) -> bool:
        if mode == "retriever":
            return False
        if mode == "rag":
            if not hasattr(pipeline, "generate"):
                raise TypeError(
                    "pipeline_mode='rag' was requested but the pipeline has no "
                    "generate() method."
                )
            return True
        if mode == "auto":
            return isinstance(pipeline, RAGPipeline)
        raise ValueError(f"Unknown pipeline_mode: {mode!r}")

    # ------------------------------------------------------------------
    # Per-sample execution
    # ------------------------------------------------------------------
    @staticmethod
    def _run_sample(
        pipeline: RetrieverPipeline,
        sample: EvalSample,
        k: int,
        call_generate: bool,
    ) -> EvalResult:
        retrieve_start = time.perf_counter()
        try:
            docs = list(pipeline.retrieve(sample.query, k=k))
        except Exception as exc:  # noqa: BLE001 - per-sample isolation is the whole point
            retrieve_ms = (time.perf_counter() - retrieve_start) * 1000.0
            logger.warning(
                "Pipeline.retrieve failed on query_id=%s: %s", sample.query_id, exc
            )
            return EvalResult(
                sample=sample,
                retrieved_docs=[],
                generated_answer=None,
                error=str(exc),
                error_stage=ErrorStage.RETRIEVE,
                retrieve_latency_ms=retrieve_ms,
            )
        retrieve_ms = (time.perf_counter() - retrieve_start) * 1000.0

        if not call_generate:
            return EvalResult(
                sample=sample,
                retrieved_docs=docs,
                retrieve_latency_ms=retrieve_ms,
            )

        generate_start = time.perf_counter()
        try:
            answer = pipeline.generate(sample.query, docs)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - per-sample isolation
            generate_ms = (time.perf_counter() - generate_start) * 1000.0
            logger.warning(
                "Pipeline.generate failed on query_id=%s: %s", sample.query_id, exc
            )
            return EvalResult(
                sample=sample,
                retrieved_docs=docs,
                generated_answer=None,
                error=str(exc),
                error_stage=ErrorStage.GENERATE,
                retrieve_latency_ms=retrieve_ms,
                generate_latency_ms=generate_ms,
            )
        generate_ms = (time.perf_counter() - generate_start) * 1000.0

        return EvalResult(
            sample=sample,
            retrieved_docs=docs,
            generated_answer=answer,
            retrieve_latency_ms=retrieve_ms,
            generate_latency_ms=generate_ms,
        )


# ----------------------------------------------------------------------
# Latency helpers
# ----------------------------------------------------------------------
def _latency_stats(values: list[float]) -> LatencyStats | None:
    """Aggregate a list of latency readings into a ``LatencyStats``.

    Returns ``None`` if the list is empty so we can tell "this stage did not
    run at all" from "this stage ran with a 0ms result".
    """
    if not values:
        return None
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    mean = sum(sorted_vals) / n
    # Nearest-rank percentiles — simpler than linear interpolation and
    # matches what every eng team prints on a dashboard.
    p50 = sorted_vals[max(0, int(round(0.50 * n)) - 1)]
    p95 = sorted_vals[max(0, int(round(0.95 * n)) - 1)]
    return LatencyStats(
        count=n,
        mean_ms=mean,
        p50_ms=p50,
        p95_ms=p95,
        min_ms=sorted_vals[0],
        max_ms=sorted_vals[-1],
    )
