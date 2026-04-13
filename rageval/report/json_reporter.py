"""JSON reporter — emits the schema defined in spec §3.8.

The shape is intentionally flat and joinable:

- ``metadata``: run-level info (timestamp, dataset, sample counts, retrieval_k).
- ``aggregate``: ``{metric_name: aggregate_score}`` — one entry per metric.
- ``per_query``: list of rows (one per ``EvalResult``), each with a status
  derived from ``error`` + ``error_stage`` and a ``metrics`` dict populated
  from the per-query scores of every metric that actually scored this query.

Status derivation (must match spec §3.8):

- ``error is None``                      → ``"success"``
- ``error is not None, stage=RETRIEVE``  → ``"error"``   (metrics is empty)
- ``error is not None, stage=GENERATE``  → ``"partial"`` (retrieval metrics
  may have scored this row, answer metrics will not)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rageval.core.types import (
    EvalMetadata,
    EvalReport,
    EvalResult,
    EvalSample,
    ErrorStage,
    LatencyStats,
    MetricResult,
    PerQueryScore,
)

__all__ = ["JSONReporter", "load_json_report"]


class JSONReporter:
    """Serialize an ``EvalReport`` to JSON."""

    def __init__(self, *, indent: int | None = 2) -> None:
        self.indent = indent

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def to_dict(self, report: EvalReport) -> dict[str, Any]:
        metric_lookup = _build_metric_lookup(report.metrics)
        metadata_dict: dict[str, Any] = {
            "timestamp": report.metadata.timestamp,
            "dataset_name": report.metadata.dataset_name,
            "num_samples": report.metadata.num_samples,
            "num_failed": report.metadata.num_failed,
            "retrieval_k": report.metadata.retrieval_k,
        }
        if report.metadata.retrieve_latency is not None:
            metadata_dict["retrieve_latency"] = _latency_to_dict(
                report.metadata.retrieve_latency
            )
        if report.metadata.generate_latency is not None:
            metadata_dict["generate_latency"] = _latency_to_dict(
                report.metadata.generate_latency
            )
        return {
            "metadata": metadata_dict,
            "aggregate": {m.name: m.aggregate for m in report.metrics},
            "per_query": [
                _row_for_result(result, metric_lookup) for result in report.results
            ],
        }

    def to_json(self, report: EvalReport) -> str:
        return json.dumps(self.to_dict(report), indent=self.indent, ensure_ascii=False)

    def write(self, report: EvalReport, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(report), encoding="utf-8")
        return target


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _build_metric_lookup(
    metrics: list[MetricResult],
) -> dict[str, dict[str, float]]:
    """metric_name -> (query_id -> score)."""
    lookup: dict[str, dict[str, float]] = {}
    for metric in metrics:
        lookup[metric.name] = {score.query_id: score.score for score in metric.per_query}
    return lookup


def _derive_status(result: EvalResult) -> str:
    if result.error is None:
        return "success"
    if result.error_stage is ErrorStage.RETRIEVE:
        return "error"
    if result.error_stage is ErrorStage.GENERATE:
        return "partial"
    # An error with no stage is treated as a hard error — conservative fallback.
    return "error"


def _row_for_result(
    result: EvalResult,
    metric_lookup: dict[str, dict[str, float]],
) -> dict[str, Any]:
    status = _derive_status(result)
    query_id = result.sample.query_id

    per_query_metrics: dict[str, float] = {}
    for metric_name, scores_by_query in metric_lookup.items():
        if query_id in scores_by_query:
            per_query_metrics[metric_name] = scores_by_query[query_id]

    row: dict[str, Any] = {
        "query_id": query_id,
        "query": result.sample.query,
        "status": status,
        "metrics": per_query_metrics,
    }

    if status == "success":
        row["retrieved_doc_ids"] = [doc.id for doc in result.retrieved_docs]
        if result.generated_answer is not None:
            row["generated_answer"] = result.generated_answer
    elif status == "error":
        row["error"] = result.error
        row["error_stage"] = result.error_stage.value if result.error_stage else None
    elif status == "partial":
        row["error"] = result.error
        row["error_stage"] = result.error_stage.value if result.error_stage else None
        row["retrieved_doc_ids"] = [doc.id for doc in result.retrieved_docs]

    if result.retrieve_latency_ms is not None:
        row["retrieve_latency_ms"] = result.retrieve_latency_ms
    if result.generate_latency_ms is not None:
        row["generate_latency_ms"] = result.generate_latency_ms

    return row


def _latency_to_dict(stats: LatencyStats) -> dict[str, Any]:
    return {
        "count": stats.count,
        "mean_ms": stats.mean_ms,
        "p50_ms": stats.p50_ms,
        "p95_ms": stats.p95_ms,
        "min_ms": stats.min_ms,
        "max_ms": stats.max_ms,
    }


def _latency_from_dict(raw: Any) -> LatencyStats | None:
    if not isinstance(raw, dict):
        return None
    return LatencyStats(
        count=int(raw.get("count", 0)),
        mean_ms=float(raw.get("mean_ms", 0.0)),
        p50_ms=float(raw.get("p50_ms", 0.0)),
        p95_ms=float(raw.get("p95_ms", 0.0)),
        min_ms=float(raw.get("min_ms", 0.0)),
        max_ms=float(raw.get("max_ms", 0.0)),
    )


# ----------------------------------------------------------------------
# JSON → EvalReport loader
# ----------------------------------------------------------------------
def load_json_report(path: str | Path) -> EvalReport:
    """Reconstruct an ``EvalReport`` from a JSON file on disk.

    This is the inverse of ``JSONReporter.write`` — but only for the fields
    the ``Comparator`` actually needs. The rehydrated ``EvalReport`` contains:

    - Full ``EvalMetadata``
    - Full ``MetricResult`` list with per-query scores
    - Stub ``EvalResult`` rows carrying ``query_id`` + ``query`` + reconstructed
      ``error`` / ``error_stage`` — enough for the comparator to diff query sets
      and for the HTML reporter to render the per-query table

    The stubs do **not** include retrieved documents or generated answers —
    those aren't in the JSON schema at all. If you need the full result
    objects, keep the in-memory ``EvalReport`` from ``Evaluator.run`` instead.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"JSON report at {path} must be a JSON object")
    return _report_from_dict(data)


def _report_from_dict(data: dict[str, Any]) -> EvalReport:
    if "metadata" not in data or "aggregate" not in data or "per_query" not in data:
        raise ValueError(
            "JSON report is missing required keys: expected 'metadata', "
            "'aggregate', and 'per_query'"
        )

    meta_raw = data["metadata"]
    metadata = EvalMetadata(
        timestamp=str(meta_raw["timestamp"]),
        dataset_name=str(meta_raw["dataset_name"]),
        num_samples=int(meta_raw["num_samples"]),
        num_failed=int(meta_raw["num_failed"]),
        retrieval_k=int(meta_raw["retrieval_k"]),
        retrieve_latency=_latency_from_dict(meta_raw.get("retrieve_latency")),
        generate_latency=_latency_from_dict(meta_raw.get("generate_latency")),
    )

    aggregate = data["aggregate"]
    per_query_rows = data["per_query"]
    if not isinstance(aggregate, dict):
        raise ValueError("JSON report 'aggregate' must be an object")
    if not isinstance(per_query_rows, list):
        raise ValueError("JSON report 'per_query' must be an array")

    # Build (metric_name -> list[PerQueryScore]) by walking the per_query rows
    # and collecting scores that mention each metric.
    metric_scores: dict[str, list[PerQueryScore]] = {
        name: [] for name in aggregate
    }
    results: list[EvalResult] = []
    for row in per_query_rows:
        if not isinstance(row, dict):
            raise ValueError("Each 'per_query' entry must be an object")
        query_id = str(row.get("query_id", ""))
        sample = EvalSample(
            query_id=query_id,
            query=str(row.get("query", "")),
        )
        error = row.get("error")
        error_stage_raw = row.get("error_stage")
        error_stage = ErrorStage(error_stage_raw) if error_stage_raw else None
        retrieve_ms = row.get("retrieve_latency_ms")
        generate_ms = row.get("generate_latency_ms")
        results.append(
            EvalResult(
                sample=sample,
                retrieved_docs=[],  # not round-tripped
                generated_answer=None,
                error=error,
                error_stage=error_stage,
                retrieve_latency_ms=float(retrieve_ms) if retrieve_ms is not None else None,
                generate_latency_ms=float(generate_ms) if generate_ms is not None else None,
            )
        )
        row_metrics = row.get("metrics", {})
        if not isinstance(row_metrics, dict):
            raise ValueError(
                f"per_query row for {query_id!r} has non-object 'metrics'"
            )
        for metric_name, score in row_metrics.items():
            if metric_name not in metric_scores:
                # Metric appears in per_query but not in aggregate — tolerate
                # by creating a new bucket so loading remains forgiving.
                metric_scores[metric_name] = []
            metric_scores[metric_name].append(
                PerQueryScore(query_id=query_id, score=float(score))
            )

    metrics: list[MetricResult] = []
    for name, agg_score in aggregate.items():
        metrics.append(
            MetricResult(
                name=name,
                aggregate=float(agg_score),
                per_query=metric_scores.get(name, []),
            )
        )

    return EvalReport(metadata=metadata, metrics=metrics, results=results)
