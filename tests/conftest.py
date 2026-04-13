"""Shared test fixtures for the RAGEval test suite."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from rageval.core.types import Document, EvalResult, EvalSample, ErrorStage


# ----------------------------------------------------------------------
# Sample data
# ----------------------------------------------------------------------
@pytest.fixture
def docs() -> dict[str, Document]:
    """A small library of documents keyed by id."""
    return {
        "d1": Document(id="d1", content="alpha"),
        "d2": Document(id="d2", content="beta"),
        "d3": Document(id="d3", content="gamma"),
        "d4": Document(id="d4", content="delta"),
        "d5": Document(id="d5", content="epsilon"),
    }


@pytest.fixture
def samples() -> list[EvalSample]:
    """A small hand-built dataset of EvalSamples."""
    return [
        EvalSample(
            query_id="q1",
            query="what is alpha?",
            expected_answer="alpha is the first letter",
            relevant_doc_ids=frozenset({"d1", "d2"}),
        ),
        EvalSample(
            query_id="q2",
            query="what is beta?",
            expected_answer="beta is the second letter",
            relevant_doc_ids=frozenset({"d2"}),
        ),
        EvalSample(
            query_id="q3",
            query="what is gamma?",
            expected_answer="gamma is the third letter",
            relevant_doc_ids=frozenset({"d3"}),
        ),
        EvalSample(
            query_id="q4",
            query="no relevant",
            expected_answer="nothing relevant",
            relevant_doc_ids=frozenset(),
        ),
    ]


@pytest.fixture
def mixed_results(samples, docs) -> list[EvalResult]:
    """A list of EvalResults with a mix of success / retrieve-fail / generate-fail."""
    return [
        # success: q1, retrieved d1 (relevant) and d3
        EvalResult(
            sample=samples[0],
            retrieved_docs=[docs["d1"], docs["d3"], docs["d4"]],
            generated_answer="alpha is the first",
        ),
        # retrieve failure: q2 — should be excluded by retrieval metrics
        EvalResult(
            sample=samples[1],
            retrieved_docs=[],
            generated_answer=None,
            error="connection timed out",
            error_stage=ErrorStage.RETRIEVE,
        ),
        # generate failure: q3 — retrieval succeeded; retrieval metrics include it
        EvalResult(
            sample=samples[2],
            retrieved_docs=[docs["d3"], docs["d2"]],
            generated_answer=None,
            error="LLM exploded",
            error_stage=ErrorStage.GENERATE,
        ),
        # success but no relevant docs in ground truth (q4)
        EvalResult(
            sample=samples[3],
            retrieved_docs=[docs["d5"]],
            generated_answer="nothing",
        ),
    ]


# ----------------------------------------------------------------------
# Mock pipelines
# ----------------------------------------------------------------------
@dataclass
class MockRetriever:
    """A retrieval-only pipeline.

    ``responses`` maps query string -> list[Document]. Any query string in
    ``raise_on`` will cause ``retrieve`` to raise ``RuntimeError``.
    """

    responses: dict[str, list[Document]]
    raise_on: set[str] = field(default_factory=set)
    calls: list[tuple[str, int]] = field(default_factory=list)

    def retrieve(self, query: str, k: int = 5) -> list[Document]:
        self.calls.append((query, k))
        if query in self.raise_on:
            raise RuntimeError(f"retrieve failed for {query!r}")
        return list(self.responses.get(query, []))[:k]


@dataclass
class MockRAGPipeline(MockRetriever):
    """A retrieve + generate pipeline."""

    answers: dict[str, str] = field(default_factory=dict)
    raise_on_generate: set[str] = field(default_factory=set)
    generate_calls: list[tuple[str, list[Document]]] = field(default_factory=list)

    def generate(self, query: str, contexts: list[Document]) -> str:
        self.generate_calls.append((query, list(contexts)))
        if query in self.raise_on_generate:
            raise RuntimeError(f"generate failed for {query!r}")
        return self.answers.get(query, f"answer-for-{query}")


@pytest.fixture
def mock_retriever(samples, docs) -> MockRetriever:
    return MockRetriever(
        responses={
            samples[0].query: [docs["d1"], docs["d2"], docs["d3"]],
            samples[1].query: [docs["d2"], docs["d4"]],
            samples[2].query: [docs["d3"], docs["d1"]],
            samples[3].query: [docs["d5"]],
        }
    )


@pytest.fixture
def mock_rag_pipeline(samples, docs) -> MockRAGPipeline:
    return MockRAGPipeline(
        responses={
            samples[0].query: [docs["d1"], docs["d2"], docs["d3"]],
            samples[1].query: [docs["d2"], docs["d4"]],
            samples[2].query: [docs["d3"], docs["d1"]],
            samples[3].query: [docs["d5"]],
        },
        answers={
            samples[0].query: "alpha is the first letter",
            samples[1].query: "beta is the second letter",
            samples[2].query: "gamma is the third letter",
            samples[3].query: "no relevant answer",
        },
    )


# ----------------------------------------------------------------------
# Fake Anthropic client for LLMJudge
# ----------------------------------------------------------------------
class _FakeMessages:
    def __init__(self, parent: "FakeAnthropicClient") -> None:
        self._parent = parent

    def create(self, **kwargs: Any) -> Any:
        self._parent.calls.append(kwargs)
        if self._parent.raise_n > 0:
            self._parent.raise_n -= 1
            raise RuntimeError("transient API failure")
        if not self._parent.scripted_responses:
            raise RuntimeError("no scripted response left")
        return self._parent.scripted_responses.pop(0)


class FakeAnthropicClient:
    """A fake Anthropic client for LLMJudge tests.

    - ``scripted_responses`` is a list of objects to return from
      ``messages.create``, in order.
    - ``raise_n`` causes the next ``raise_n`` calls to raise instead.
    - ``calls`` records each kwargs passed to ``messages.create``.
    """

    def __init__(
        self,
        scripted_responses: list[Any] | None = None,
        raise_n: int = 0,
    ) -> None:
        self.scripted_responses = list(scripted_responses or [])
        self.raise_n = raise_n
        self.calls: list[dict[str, Any]] = []
        self.messages = _FakeMessages(self)


def make_tool_use_response(score: int, *, as_dict: bool = False, name: str = "submit_evaluation") -> Any:
    """Build a fake Anthropic response with a single submit_evaluation tool_use block."""
    if as_dict:
        return {
            "content": [
                {
                    "type": "tool_use",
                    "name": name,
                    "input": {"score": score, "reasoning": f"score is {score}"},
                }
            ]
        }

    @dataclass
    class _Block:
        type: str
        name: str
        input: dict[str, Any]

    @dataclass
    class _Response:
        content: list[Any]

    return _Response(
        content=[
            _Block(
                type="tool_use",
                name=name,
                input={"score": score, "reasoning": f"score is {score}"},
            )
        ]
    )


@pytest.fixture
def fake_anthropic_client() -> FakeAnthropicClient:
    return FakeAnthropicClient()
