"""Core types, protocols, and the Evaluator runner."""

from rageval.core.evaluator import Evaluator
from rageval.core.pipeline import RAGPipeline, RetrieverPipeline
from rageval.core.types import (
    Document,
    EvalMetadata,
    EvalReport,
    EvalResult,
    EvalSample,
    ErrorStage,
    Metric,
    MetricResult,
    PerQueryScore,
)

__all__ = [
    "Document",
    "EvalMetadata",
    "EvalReport",
    "EvalResult",
    "EvalSample",
    "ErrorStage",
    "Evaluator",
    "Metric",
    "MetricResult",
    "PerQueryScore",
    "RAGPipeline",
    "RetrieverPipeline",
]
