"""RAGEval — pipeline-agnostic, component-aware evaluation for RAG systems."""

from rageval.compare import Comparator, CompareReport, MetricDelta, QueryDelta
from rageval.core.evaluator import Evaluator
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

__version__ = "0.1.0"

__all__ = [
    "Comparator",
    "CompareReport",
    "Document",
    "EvalMetadata",
    "EvalReport",
    "EvalResult",
    "EvalSample",
    "ErrorStage",
    "Evaluator",
    "LatencyStats",
    "MetricDelta",
    "MetricResult",
    "PerQueryScore",
    "QueryDelta",
    "__version__",
]
