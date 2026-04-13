"""Shared data types for RAGEval.

These types form the public vocabulary of the library. They are deliberately
plain dataclasses (with ``frozen=True`` where appropriate) so users can construct,
inspect, and serialize them without framework buy-in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "Document",
    "EvalMetadata",
    "EvalReport",
    "EvalResult",
    "EvalSample",
    "ErrorStage",
    "LatencyStats",
    "Metric",
    "MetricResult",
    "PerQueryScore",
]


@dataclass(frozen=True)
class Document:
    """A single retrieved (or ground-truth) document.

    ``id`` is the join key used by retrieval metrics — whatever the pipeline
    returns here is compared against ``EvalSample.relevant_doc_ids``.
    """

    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalSample:
    """Immutable input to the evaluator.

    The evaluator never mutates ``EvalSample`` instances, so the same
    ``list[EvalSample]`` can be safely reused across multiple ``Evaluator.run``
    calls (which is critical for the Week 2 comparator).
    """

    query_id: str
    query: str
    expected_answer: str | None = None
    relevant_doc_ids: frozenset[str] = field(default_factory=frozenset)


class ErrorStage(Enum):
    """Which stage of the pipeline failed on a given sample."""

    RETRIEVE = "retrieve"
    GENERATE = "generate"


@dataclass
class EvalResult:
    """Produced by the evaluator for a single sample.

    ``error_stage`` distinguishes retrieval failures from generation failures:
    a ``RETRIEVE`` failure invalidates the whole sample, while a ``GENERATE``
    failure still leaves the retrieval step intact and metrics that only look
    at ``retrieved_docs`` should still include this sample.
    """

    sample: EvalSample
    retrieved_docs: list[Document] = field(default_factory=list)
    generated_answer: str | None = None
    error: str | None = None
    error_stage: ErrorStage | None = None
    # Wall-clock milliseconds for each stage. ``None`` when a stage did not run
    # (e.g. retrieve-only pipelines have no generate latency; a RETRIEVE error
    # still records the time spent before the exception was raised).
    retrieve_latency_ms: float | None = None
    generate_latency_ms: float | None = None


@dataclass
class PerQueryScore:
    """A metric score for a single query, joinable back to ``EvalResult`` via ``query_id``."""

    query_id: str
    score: float


@dataclass
class MetricResult:
    """The output of a single ``Metric.compute`` call.

    ``name`` is repeated from the metric itself so downstream consumers
    (e.g. the reporter) don't need a handle on the metric instance — the
    evaluator validates that ``name`` matches ``metric.name`` on its way out.
    """

    name: str
    aggregate: float
    per_query: list[PerQueryScore]


@dataclass
class LatencyStats:
    """Aggregated wall-clock stats for a single pipeline stage.

    All values are milliseconds. ``count`` is the number of samples that
    contributed (i.e. had a non-``None`` latency reading for the stage).
    When ``count == 0`` the other fields are all ``0.0``.
    """

    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float


@dataclass
class EvalMetadata:
    """High-level run metadata for a single report."""

    timestamp: str  # ISO 8601
    dataset_name: str
    num_samples: int
    num_failed: int
    retrieval_k: int
    retrieve_latency: LatencyStats | None = None
    generate_latency: LatencyStats | None = None


@dataclass
class EvalReport:
    """Full report bundle: metadata + metrics + raw per-sample results.

    The reporter consumes this. The raw ``results`` list is what lets the
    JSON reporter emit per-query rows (including error/partial rows where
    no metric scores exist).
    """

    metadata: EvalMetadata
    metrics: list[MetricResult]
    results: list[EvalResult]


@runtime_checkable
class Metric(Protocol):
    """Protocol implemented by every metric class.

    Metric classes are responsible for their own filtering — retrieval metrics
    skip samples where ``error_stage == RETRIEVE``; answer metrics skip samples
    where ``generated_answer`` is ``None`` or ``error`` is set.

    Metric instances that accept a ``k`` constructor argument SHOULD also
    expose it as a public ``k`` attribute so the evaluator can auto-derive
    its retrieval depth.
    """

    @property
    def name(self) -> str:
        """Unique metric name that must encode parameters (e.g. ``recall@5``)."""
        ...

    def compute(self, results: list[EvalResult]) -> MetricResult:  # pragma: no cover - protocol
        ...
