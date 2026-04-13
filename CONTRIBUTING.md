# Contributing to RAGEval

Thanks for wanting to contribute! Here's how to get going fast.

## Setup

```bash
git clone https://github.com/rageval/rageval.git
cd rageval
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pytest -q          # should pass in < 1s
```

## Running tests

```bash
pytest -q                                           # fast run
pytest --cov=rageval --cov-report=term-missing -q   # with coverage
python examples/e2e_mock.py                         # end-to-end smoke
```

Coverage must stay above 95%. The CI enforces this on every PR.

## Code style

- **Type hints everywhere.** `from __future__ import annotations` at the top of every file.
- **No ABCs for public contracts.** Use `typing.Protocol` + `@runtime_checkable`.
- **Docstrings explain the *why***, not the *what*. Module-level docstrings cross-reference spec sections.
- Errors are loud at config time, quiet at sample time. Config mistakes raise before the loop starts. Per-sample failures produce an `EvalResult` with an `error_stage` and the loop continues.

## Adding a new metric

1. Create the class in `rageval/metrics/retrieval.py` (or `answer.py`).
2. Follow the `Metric` protocol: `name` property + `compute(results) -> MetricResult`.
3. Add to `__all__` in the module and in `rageval/metrics/__init__.py`.
4. Wire into `_METRIC_CONSTRUCTORS` in `rageval/cli.py` if it takes a `k` param.
5. Add tests in `tests/test_retrieval.py` (or `test_answer.py`).
6. Add to the parametrized constructor/name tests.
7. Update the README metrics table.

## Pull requests

- Keep PRs focused. One metric or one feature per PR.
- Include tests. Untested code won't be merged.
- Run the full test suite locally before pushing.

## Design decisions

The authoritative spec lives at `docs/superpowers/specs/2026-04-03-rageval-mvp-design.md`. Read it before making non-trivial changes. The `CLAUDE.md` file has a condensed set of rules learned the hard way.
