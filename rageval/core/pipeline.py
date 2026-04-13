"""Pipeline protocols.

Users implement whichever of these two protocols matches their use case:

- ``RetrieverPipeline`` if you only have a retriever (BEIR-style evaluation).
- ``RAGPipeline`` if you have a full retrieve + generate pipeline.

Both use ``typing.Protocol`` so users do not need to inherit from our classes —
structural typing is enough. ``runtime_checkable`` lets the evaluator decide
whether to call ``generate()`` via an ``isinstance`` check when
``pipeline_mode="auto"``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from rageval.core.types import Document

__all__ = ["RAGPipeline", "RetrieverPipeline"]


@runtime_checkable
class RetrieverPipeline(Protocol):
    """A retrieval-only pipeline."""

    def retrieve(self, query: str, k: int = 5) -> list[Document]:
        """Return the top-``k`` retrieved documents for the query."""
        ...


@runtime_checkable
class RAGPipeline(RetrieverPipeline, Protocol):
    """A full RAG pipeline: retrieve + generate."""

    def generate(self, query: str, contexts: list[Document]) -> str:
        """Generate an answer given the query and the retrieved contexts."""
        ...
