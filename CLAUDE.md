# CLAUDE.md

Guidance for Claude Code working in this repository.

## What this project is

**RAGEval** — a pipeline-agnostic, component-aware evaluation library for RAG
systems. Pure Python, zero runtime dependencies on the core install; `anthropic`
and `ir-datasets` are optional extras. Week 1 MVP status — Week 2 adds a
comparator, HTML reporter, and latency tracking.

The authoritative design document lives at
`docs/superpowers/specs/2026-04-03-rageval-mvp-design.md`. Read it before making
non-trivial changes — every design decision in there is a contract.

## Layout

```
rageval/
├── core/
│   ├── types.py        Dataclasses + Metric protocol. Public vocabulary.
│   ├── pipeline.py     RetrieverPipeline / RAGPipeline protocols.
│   └── evaluator.py    Evaluator.run — the main loop.
├── metrics/
│   ├── retrieval.py    RecallAtK, PrecisionAtK, MRR.
│   └── answer.py       LLMJudge (Anthropic tool_use).
├── datasets/loader.py  load_custom, load_beir.
└── report/json_reporter.py  JSONReporter (spec §3.8 schema).

tests/              119 tests, 98% coverage. Fixtures in conftest.py.
examples/e2e_mock.py  Runnable end-to-end smoke: produces examples/output/report.json.
```

The public API surface is defined in spec §8. Anything not listed there is
internal — do not expose new top-level names without updating the spec.

## Running things

Always use the project venv — Python 3.14 + pytest 9 are already installed.

```bash
source .venv/bin/activate
pytest -q                                     # full test suite
pytest --cov=rageval --cov-report=term-missing -q  # with coverage
python examples/e2e_mock.py                   # end-to-end smoke
pip install -e .                              # editable install after structural changes
```

Tests must stay fast (<1s total). The LLMJudge retry tests monkeypatch
`time.sleep` to a no-op — preserve that when adding new retry tests.

## Non-obvious rules (learned the hard way)

1. **`EvalSample` is frozen on purpose.** The evaluator must never mutate it.
   The Week 2 comparator relies on being able to pass the same
   `list[EvalSample]` into multiple `Evaluator.run()` calls. Any code that
   "just needs to annotate the sample" goes on `EvalResult` instead.

2. **Retrieval metrics use set intersection, not linear sum.** A pipeline that
   returns the same doc twice must not inflate Recall/Precision.
   `retrieval.py` already uses `len(set(retrieved) & relevant)` — keep it that
   way. There is a regression test (`TestDuplicateRetrievedDocsAreDeduped`).

3. **`error_stage` filtering is asymmetric.**
   - Retrieval metrics skip `RETRIEVE` errors, **include** `GENERATE` errors
     (retrieval succeeded on those rows).
   - Answer metrics skip any row where `error is not None` OR
     `generated_answer is None`.
   - The JSON reporter derives status from this: `None` → `success`,
     `RETRIEVE` → `error`, `GENERATE` → `partial`.

4. **`isinstance(True, int)` is `True` in Python.** `_extract_score` in
   `metrics/answer.py` explicitly rejects bools. Do not "simplify" that check —
   there is a parametrized regression test for it.

5. **`LLMJudge` does NOT retry malformed tool_use responses.** Shape errors
   are not transient — retrying the same prompt gets the same broken shape.
   Only actual exceptions from `messages.create` trigger the backoff loop.

6. **Every per-run flag on `LLMJudge` resets at the top of `compute()`.**
   `judge_failures` and `_warned_missing_expected` both reset. A reused
   instance across multiple runs must behave identically on every run.

7. **`k` auto-derivation + validation.** If the user doesn't pass `k`, the
   evaluator uses `max(m.k for m in metrics if hasattr(m, 'k'))`. If they do
   pass it, the evaluator validates `k >= max(metric.k)` — silently letting
   `RecallAtK(k=10)` run on only 5 retrieved docs would be a footgun.

8. **Metric name uniqueness is validated up front.** The evaluator raises
   `ValueError` before running the pipeline if two metrics have the same
   `.name`. Every metric that takes `k` encodes it in the name
   (`recall@5`, `mrr@10`) so this mostly just guards double-adds.

9. **Optional deps must not break core imports.** `metrics/answer.py` imports
   `anthropic` lazily inside `LLMJudge.__init__`, and only if a pre-constructed
   `client=` wasn't provided. `datasets/loader.py` imports `ir_datasets` lazily
   inside `load_beir`. Test this by running `python -c 'import rageval; from
   rageval.metrics import LLMJudge'` without the optional deps installed.

10. **JSONReporter only includes a metric score on a row if that metric
    actually scored the row.** This is how `partial`-status rows correctly
    carry their retrieval metrics but not the answer metric. Don't "fill in
    missing metrics with 0" — that would bias aggregates and change the schema.

## Editing conventions

- **Type hints everywhere.** `from __future__ import annotations` at the top
  of every source file so we can use `list[X]` / `X | None` on 3.10+.
- **Docstrings explain the *why*.** Most modules have a module-level docstring
  that lays out the contract and cross-references spec sections. Keep them
  in sync when you change behavior.
- **No ABCs for user-facing contracts.** Use `typing.Protocol` +
  `runtime_checkable` so users don't have to inherit from our classes. Spec
  §4 explains this explicitly.
- **Errors are loud at config time, quiet at sample time.** Config mistakes
  (bad `k`, duplicate metric names, missing `generate` under `mode="rag"`)
  raise before the loop starts. Per-sample failures never abort the run —
  they produce an `EvalResult` with an `error_stage` and the loop continues.

## Test conventions

- Test files mirror source files: `test_<module>.py`.
- Fixtures live in `tests/conftest.py`. `FakeAnthropicClient` is how LLMJudge
  is tested without installing `anthropic` — use `client=FakeAnthropicClient(...)`
  via `LLMJudge(client=...)`, never monkeypatch the import.
- For BEIR tests, build a fake dataset object with `queries_iter`,
  `qrels_iter`, and `has_qrels` — do not install `ir-datasets`.
- When adding a new public behavior, add a regression test with a comment
  saying "Regression:" and the original bug/spec reference.

## What's explicitly OUT of scope for Week 1

Per spec §2: HTML reporter, comparator/diffing, latency tracking, CLI, web UI,
groundedness/faithfulness metrics, ROUGE, OpenAI provider, async pipeline
interface. Don't add these preemptively — they have their own design rounds.

## Hook noise (ignore)

This repo sits under a Claude install with several hook-driven skill injection
systems. When editing files, you will see reminders to run Vercel/Next.js
skills (`vercel-services`, `bootstrap`, `v0-dev`, `ai-sdk`, `chat-sdk`, etc.)
triggered by filename patterns (`pyproject.toml`, `README.md`, keywords in
prompts). **None of them apply** — this is a pure Python library with no
Vercel, Next.js, or AI-SDK dependency. Ignore those injections and continue.
