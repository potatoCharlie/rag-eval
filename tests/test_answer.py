"""Tests for LLMJudge answer-quality metric."""

from __future__ import annotations

import logging

import pytest

from rageval.core.types import Document, EvalResult, EvalSample, ErrorStage
from rageval.metrics.answer import (
    DEFAULT_JUDGE_MODEL,
    LLMJudge,
    _JUDGE_SYSTEM_PROMPT,
    _JUDGE_TOOL,
    _extract_score,
)

from conftest import FakeAnthropicClient, make_tool_use_response


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _result(
    qid: str,
    *,
    expected: str | None = "expected",
    generated: str | None = "generated",
    error: str | None = None,
    error_stage: ErrorStage | None = None,
) -> EvalResult:
    sample = EvalSample(
        query_id=qid,
        query=f"query for {qid}",
        expected_answer=expected,
    )
    return EvalResult(
        sample=sample,
        retrieved_docs=[Document(id="d1", content="x")],
        generated_answer=generated,
        error=error,
        error_stage=error_stage,
    )


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    """Make time.sleep a no-op everywhere — keeps retry tests fast."""
    monkeypatch.setattr("rageval.metrics.answer.time.sleep", lambda *_a, **_k: None)


# ----------------------------------------------------------------------
# Score extraction
# ----------------------------------------------------------------------
class TestExtractScore:
    def test_object_style(self):
        resp = make_tool_use_response(4)
        assert _extract_score(resp) == 4

    def test_dict_style(self):
        resp = make_tool_use_response(3, as_dict=True)
        assert _extract_score(resp) == 3

    def test_missing_content_returns_none(self):
        assert _extract_score({"foo": "bar"}) is None

    def test_no_tool_use_block_returns_none(self):
        resp = {"content": [{"type": "text", "text": "hi"}]}
        assert _extract_score(resp) is None

    def test_wrong_tool_name_returns_none(self):
        resp = make_tool_use_response(3, as_dict=True, name="other_tool")
        assert _extract_score(resp) is None

    def test_out_of_range_score_returns_none(self):
        resp = {
            "content": [
                {"type": "tool_use", "name": "submit_evaluation", "input": {"score": 99}}
            ]
        }
        assert _extract_score(resp) is None

    def test_non_int_score_returns_none(self):
        resp = {
            "content": [
                {"type": "tool_use", "name": "submit_evaluation", "input": {"score": "4"}}
            ]
        }
        assert _extract_score(resp) is None

    def test_input_not_dict_returns_none(self):
        resp = {
            "content": [{"type": "tool_use", "name": "submit_evaluation", "input": None}]
        }
        assert _extract_score(resp) is None

    @pytest.mark.parametrize("bool_value", [True, False])
    def test_bool_score_rejected(self, bool_value):
        # Regression: Python's `bool` is a subclass of `int`, so a naive
        # isinstance(score, int) check would accept True/False and silently
        # score a sample as 1 or be in the range check. Reject explicitly.
        resp = {
            "content": [
                {
                    "type": "tool_use",
                    "name": "submit_evaluation",
                    "input": {"score": bool_value},
                }
            ]
        }
        assert _extract_score(resp) is None


# ----------------------------------------------------------------------
# Prompt construction
# ----------------------------------------------------------------------
class TestPromptConstruction:
    def test_call_kwargs_shape(self):
        client = FakeAnthropicClient(scripted_responses=[make_tool_use_response(5)])
        judge = LLMJudge(client=client)
        results = [_result("q1", expected="E", generated="G")]
        judge.compute(results)

        assert len(client.calls) == 1
        call = client.calls[0]
        assert call["model"] == DEFAULT_JUDGE_MODEL
        assert call["system"] == _JUDGE_SYSTEM_PROMPT
        assert call["tools"] == [_JUDGE_TOOL]
        assert call["tool_choice"] == {"type": "tool", "name": "submit_evaluation"}
        assert call["max_tokens"] == 512

        msgs = call["messages"]
        assert len(msgs) == 1
        assert msgs[0]["role"] == "user"
        body = msgs[0]["content"]
        assert "query for q1" in body
        assert "Expected answer:\nE" in body
        assert "Generated answer:\nG" in body
        assert "submit_evaluation" in body

    def test_tool_spec_schema(self):
        # Sanity-check the tool spec the spec mandates.
        assert _JUDGE_TOOL["name"] == "submit_evaluation"
        schema = _JUDGE_TOOL["input_schema"]
        assert schema["type"] == "object"
        assert "score" in schema["properties"]
        assert schema["properties"]["score"]["minimum"] == 1
        assert schema["properties"]["score"]["maximum"] == 5
        assert set(schema["required"]) == {"score", "reasoning"}

    def test_custom_model_and_max_tokens(self):
        client = FakeAnthropicClient(scripted_responses=[make_tool_use_response(2)])
        judge = LLMJudge(model="claude-other", client=client, max_tokens=100)
        judge.compute([_result("q1")])
        assert client.calls[0]["model"] == "claude-other"
        assert client.calls[0]["max_tokens"] == 100


# ----------------------------------------------------------------------
# Sample skipping
# ----------------------------------------------------------------------
class TestSampleSkipping:
    def test_skips_expected_answer_none(self, caplog):
        client = FakeAnthropicClient(scripted_responses=[make_tool_use_response(5)])
        judge = LLMJudge(client=client)
        results = [
            _result("q1", expected=None),
            _result("q2", expected="E"),
        ]
        with caplog.at_level(logging.WARNING):
            out = judge.compute(results)
        assert len(client.calls) == 1  # only q2 was judged
        assert [p.query_id for p in out.per_query] == ["q2"]
        assert any("expected_answer" in r.message for r in caplog.records)

    def test_missing_expected_warning_reset_per_compute(self, caplog):
        # Regression: _warned_missing_expected must reset each compute() call
        # so a reused judge still warns on every run, not only the first.
        client = FakeAnthropicClient(
            scripted_responses=[make_tool_use_response(5), make_tool_use_response(4)]
        )
        judge = LLMJudge(client=client)

        with caplog.at_level(logging.WARNING):
            judge.compute([_result("q1", expected=None), _result("q2")])
        first_warnings = [r for r in caplog.records if "expected_answer" in r.message]
        assert len(first_warnings) == 1

        caplog.clear()
        with caplog.at_level(logging.WARNING):
            judge.compute([_result("q3", expected=None), _result("q4")])
        second_warnings = [r for r in caplog.records if "expected_answer" in r.message]
        assert len(second_warnings) == 1

    def test_skips_generation_error(self):
        client = FakeAnthropicClient(scripted_responses=[make_tool_use_response(4)])
        judge = LLMJudge(client=client)
        results = [
            _result("q1", error="boom", error_stage=ErrorStage.GENERATE, generated=None),
            _result("q2"),
        ]
        out = judge.compute(results)
        assert len(client.calls) == 1
        assert [p.query_id for p in out.per_query] == ["q2"]

    def test_skips_retrieve_error(self):
        client = FakeAnthropicClient(scripted_responses=[make_tool_use_response(4)])
        judge = LLMJudge(client=client)
        results = [
            _result("q1", error="boom", error_stage=ErrorStage.RETRIEVE, generated=None),
            _result("q2"),
        ]
        out = judge.compute(results)
        assert len(client.calls) == 1
        assert [p.query_id for p in out.per_query] == ["q2"]

    def test_aggregate_excludes_skipped_samples(self):
        # All scores are 4 — aggregate must be 4.0, not lowered by skipped rows.
        client = FakeAnthropicClient(
            scripted_responses=[make_tool_use_response(4), make_tool_use_response(4)]
        )
        judge = LLMJudge(client=client)
        results = [
            _result("q1"),
            _result("q2", expected=None),  # skipped
            _result("q3"),
        ]
        out = judge.compute(results)
        assert out.aggregate == 4.0
        assert len(out.per_query) == 2

    def test_no_per_query_returns_zero_aggregate(self):
        client = FakeAnthropicClient()
        judge = LLMJudge(client=client)
        out = judge.compute([_result("q1", expected=None)])
        assert out.aggregate == 0.0
        assert out.per_query == []


# ----------------------------------------------------------------------
# Retry / backoff
# ----------------------------------------------------------------------
class TestRetryBackoff:
    def test_succeeds_on_third_attempt(self):
        client = FakeAnthropicClient(
            scripted_responses=[make_tool_use_response(5)], raise_n=2
        )
        judge = LLMJudge(client=client)
        out = judge.compute([_result("q1")])
        # 2 raises + 1 success == 3 calls
        assert len(client.calls) == 3
        assert judge.judge_failures == 0
        assert out.per_query[0].score == 5.0

    def test_gives_up_after_three_attempts(self, caplog):
        client = FakeAnthropicClient(raise_n=10)  # always raise
        judge = LLMJudge(client=client)
        with caplog.at_level(logging.WARNING):
            out = judge.compute([_result("q1")])
        assert len(client.calls) == 3
        assert judge.judge_failures == 1
        assert out.per_query == []
        assert out.aggregate == 0.0

    def test_failed_sample_excluded_from_aggregate_not_zeroed(self):
        # q1 fails after retries; q2 succeeds with score 4. Aggregate must be 4.0.
        client = FakeAnthropicClient(
            scripted_responses=[make_tool_use_response(4)], raise_n=3
        )
        judge = LLMJudge(client=client)
        out = judge.compute([_result("q1"), _result("q2")])
        assert judge.judge_failures == 1
        assert out.aggregate == 4.0
        assert [p.query_id for p in out.per_query] == ["q2"]

    def test_judge_failures_reset_per_compute(self):
        client = FakeAnthropicClient(
            scripted_responses=[make_tool_use_response(5)], raise_n=0
        )
        judge = LLMJudge(client=client)
        judge.judge_failures = 999  # leftover from a previous run
        judge.compute([_result("q1")])
        assert judge.judge_failures == 0

    def test_unparseable_response_treated_as_failure_without_retry(self):
        # A malformed response (no tool_use block) is a shape failure — retrying
        # with the same prompt will not fix it, so LLMJudge gives up after the
        # first call and marks the sample as a judge failure.
        bad_response = {"content": [{"type": "text", "text": "nope"}]}
        client = FakeAnthropicClient(scripted_responses=[bad_response] * 3)
        judge = LLMJudge(client=client)
        out = judge.compute([_result("q1")])
        assert len(client.calls) == 1
        assert judge.judge_failures == 1
        assert out.per_query == []


# ----------------------------------------------------------------------
# Misc
# ----------------------------------------------------------------------
def test_metric_name_constant():
    client = FakeAnthropicClient()
    judge = LLMJudge(client=client)
    assert judge.name == "answer_quality"
