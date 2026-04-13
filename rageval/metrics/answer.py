"""LLM-as-judge for answer quality.

Uses the Anthropic API tool-use feature to get a strict JSON payload back
from the model — no fragile text parsing.

Failure model:

- Samples with ``expected_answer is None`` are skipped (the LLMJudge rubric
  is reference-based). A single warning is logged on first occurrence.
- Samples with ``error is not None`` or ``generated_answer is None`` are skipped.
- Transient Anthropic API errors are retried with exponential backoff
  (up to 3 attempts). Once exhausted, the sample is excluded from the
  aggregate (not scored as 0) and ``judge_failures`` is incremented.
- A final warning with the total ``judge_failures`` count is logged at the
  end of ``compute()``.

Anthropic is an optional dependency. ``LLMJudge.__init__`` raises
``ImportError`` with install instructions if the ``anthropic`` package is
not available, so the core install stays dep-free.
"""

from __future__ import annotations

import logging
import os
import time
from statistics import mean
from typing import Any

from rageval.core.types import EvalResult, MetricResult, PerQueryScore

__all__ = ["DEFAULT_JUDGE_MODEL", "LLMJudge"]

logger = logging.getLogger(__name__)

DEFAULT_JUDGE_MODEL = "claude-sonnet-4-20250514"

_MAX_RETRIES = 3
_INITIAL_BACKOFF_SECONDS = 1.0

_JUDGE_TOOL: dict[str, Any] = {
    "name": "submit_evaluation",
    "description": "Submit the evaluation score and reasoning for this answer.",
    "input_schema": {
        "type": "object",
        "properties": {
            "score": {
                "type": "integer",
                "minimum": 1,
                "maximum": 5,
                "description": (
                    "Quality of the generated answer compared to the expected "
                    "answer on a 1-5 scale."
                ),
            },
            "reasoning": {
                "type": "string",
                "description": "Short explanation of why this score was chosen.",
            },
        },
        "required": ["score", "reasoning"],
    },
}

_JUDGE_SYSTEM_PROMPT = (
    "You are an impartial evaluator of answer quality for RAG systems.\n"
    "\n"
    "Rate the generated answer against the expected answer on a 1-5 scale:\n"
    "  5 — Fully correct, complete, and well-phrased.\n"
    "  4 — Mostly correct and complete, minor issues.\n"
    "  3 — Partially correct, some important facts missing or wrong.\n"
    "  2 — Largely incorrect, a few fragments of truth.\n"
    "  1 — Wrong, hallucinated, or irrelevant.\n"
    "\n"
    "You MUST call the submit_evaluation tool. Do not respond with free text."
)


class LLMJudge:
    """Reference-based LLM-as-judge metric.

    Parameters
    ----------
    model:
        Anthropic model id to use. Defaults to ``DEFAULT_JUDGE_MODEL``.
    api_key:
        API key override. Defaults to ``ANTHROPIC_API_KEY`` env var, which
        is what the underlying ``anthropic`` client does by default anyway.
    client:
        Optional pre-constructed Anthropic client. Primarily used by tests
        to inject a fake. If provided, ``anthropic`` does not need to be
        installed at the import site.
    max_tokens:
        Max tokens for the judge completion. Default 512 is plenty for a
        score + a short paragraph of reasoning.
    """

    name = "answer_quality"

    def __init__(
        self,
        model: str = DEFAULT_JUDGE_MODEL,
        api_key: str | None = None,
        *,
        client: Any = None,
        max_tokens: int = 512,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.judge_failures = 0
        self._warned_missing_expected = False

        if client is not None:
            self._client = client
            return

        try:
            import anthropic  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - trivially exercised via fake
            raise ImportError(
                "LLMJudge requires the 'anthropic' package. "
                "Install it with: pip install 'rageval[anthropic]'"
            ) from exc

        resolved_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY")
        self._client = anthropic.Anthropic(api_key=resolved_key)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def compute(self, results: list[EvalResult]) -> MetricResult:
        # Reset per-run state so a single LLMJudge instance reused across
        # multiple Evaluator.run() calls behaves the same on every run.
        self.judge_failures = 0
        self._warned_missing_expected = False
        per_query: list[PerQueryScore] = []
        skipped_missing_expected = 0

        for result in results:
            sample = result.sample

            # Skip rows where generation never produced an answer.
            if result.error is not None or result.generated_answer is None:
                continue

            if sample.expected_answer is None:
                skipped_missing_expected += 1
                continue

            score = self._judge_one(
                query=sample.query,
                expected=sample.expected_answer,
                generated=result.generated_answer,
            )
            if score is None:
                self.judge_failures += 1
                continue

            per_query.append(PerQueryScore(query_id=sample.query_id, score=float(score)))

        if skipped_missing_expected and not self._warned_missing_expected:
            logger.warning(
                "LLMJudge requires expected_answer; skipping %d samples "
                "without ground truth answers.",
                skipped_missing_expected,
            )
            self._warned_missing_expected = True

        if self.judge_failures:
            logger.warning(
                "LLMJudge: %d samples excluded due to API failures after retries.",
                self.judge_failures,
            )

        aggregate = mean(p.score for p in per_query) if per_query else 0.0
        return MetricResult(name=self.name, aggregate=aggregate, per_query=per_query)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _judge_one(self, *, query: str, expected: str, generated: str) -> int | None:
        """Call the judge for a single sample. Returns None on permanent failure."""
        user_message = (
            f"Query:\n{query}\n\n"
            f"Expected answer:\n{expected}\n\n"
            f"Generated answer:\n{generated}\n\n"
            "Call submit_evaluation with your score and reasoning."
        )

        backoff = _INITIAL_BACKOFF_SECONDS
        last_error: Exception | None = None
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response = self._client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    system=_JUDGE_SYSTEM_PROMPT,
                    tools=[_JUDGE_TOOL],
                    tool_choice={"type": "tool", "name": "submit_evaluation"},
                    messages=[{"role": "user", "content": user_message}],
                )
            except Exception as exc:  # noqa: BLE001 - we retry on anything
                last_error = exc
                logger.warning(
                    "LLMJudge API call failed (attempt %d/%d): %s",
                    attempt,
                    _MAX_RETRIES,
                    exc,
                )
                if attempt < _MAX_RETRIES:
                    time.sleep(backoff)
                    backoff *= 2
                continue

            score = _extract_score(response)
            if score is not None:
                return score

            # Malformed response is not a transient failure — retrying with
            # the same prompt will get the same shape. Give up immediately.
            logger.warning(
                "LLMJudge response missing valid submit_evaluation tool_use; "
                "not retrying (this is a model/API shape failure)."
            )
            return None

        logger.warning("LLMJudge: giving up on sample after %d attempts (%s)", _MAX_RETRIES, last_error)
        return None


def _extract_score(response: Any) -> int | None:
    """Pull the ``score`` field out of a ``submit_evaluation`` tool_use block.

    Supports both the real ``anthropic`` SDK (with ``content`` blocks that
    have ``.type`` / ``.name`` / ``.input`` attributes) and plain-dict fakes
    used by tests. Returns ``None`` if the response shape is unexpected.
    """
    content = getattr(response, "content", None)
    if content is None and isinstance(response, dict):
        content = response.get("content")
    if not content:
        return None

    for block in content:
        block_type = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
        if block_type != "tool_use":
            continue
        block_name = getattr(block, "name", None) or (block.get("name") if isinstance(block, dict) else None)
        if block_name != "submit_evaluation":
            continue
        block_input = getattr(block, "input", None)
        if block_input is None and isinstance(block, dict):
            block_input = block.get("input")
        if not isinstance(block_input, dict):
            return None
        score = block_input.get("score")
        # NB: bool is a subclass of int in Python, so an explicit bool check is
        # required to prevent a `True` response from being silently scored as 1.
        if isinstance(score, int) and not isinstance(score, bool) and 1 <= score <= 5:
            return score
        return None
    return None
