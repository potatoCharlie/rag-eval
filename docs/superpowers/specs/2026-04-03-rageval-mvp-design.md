# RAGEval Week 1 MVP — Design Spec

**Date:** 2026-04-03
**Status:** Final (v3.1 — revised after three rounds of architectural review)
**Scope:** Week 1 MVP — core eval loop, retrieval metrics, LLM-as-judge, JSON report

---

## 1. Problem

Engineers iterating on RAG pipelines lack a rigorous, component-aware evaluation tool. Existing solutions (Ragas, LangSmith) either lock you into LangChain, lack statistical rigor, or don't support component-level analysis. RAGEval provides pipeline-agnostic, multi-dimensional evaluation that runs fully local.

## 2. Week 1 MVP Scope

**In scope:**
- Core eval loop — run a single pipeline against a ground-truth dataset
- Retrieval metrics — Recall@K, Precision@K, MRR
- LLM-as-judge for answer quality (Anthropic Claude as default provider)
- JSON report output (aggregate + per-query breakdown)
- BEIR dataset loading (via optional `ir_datasets`)
- End-to-end test on SciFact dataset

**Explicitly out of scope (future work):**
- HTML reporter, comparator/diffing, latency tracking, CLI, web UI
- Groundedness/faithfulness metrics, ROUGE (weak proxy — add later if requested)
- OpenAI provider support
- Async pipeline interface

## 3. Architecture

### 3.1 Module Layout

```
rageval/
├── __init__.py
├── core/
│   ├── __init__.py
│   ├── pipeline.py        # Pipeline protocol definitions (Retriever + RAG)
│   ├── types.py           # Shared data types (Document, EvalSample, EvalResult, etc.)
│   ├── evaluator.py       # Main eval runner
│   └── metrics.py         # Metric protocol definition
├── metrics/
│   ├── __init__.py
│   ├── retrieval.py       # Recall@K, Precision@K, MRR
│   └── answer.py          # LLM-as-judge
├── llm/
│   ├── __init__.py
│   └── anthropic.py       # Anthropic API wrapper for judge
├── datasets/
│   ├── __init__.py
│   └── loader.py          # BEIR loader + custom dataset support
├── report/
│   ├── __init__.py
│   └── json_reporter.py   # JSON report generation
tests/
├── conftest.py            # Shared fixtures (mock pipeline, sample dataset)
├── test_retrieval.py
├── test_answer.py
├── test_evaluator.py
├── test_loader.py
└── test_json_reporter.py
pyproject.toml
```

### 3.2 Core Abstractions

#### Document

```python
@dataclass(frozen=True)
class Document:
    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
```

#### Pipeline Protocols

Two protocols — retrieval-only and full RAG:

```python
from typing import Protocol, runtime_checkable

@runtime_checkable
class RetrieverPipeline(Protocol):
    def retrieve(self, query: str, k: int = 5) -> list[Document]:
        """Return top-k retrieved documents for the query."""
        ...

@runtime_checkable
class RAGPipeline(RetrieverPipeline, Protocol):
    def generate(self, query: str, contexts: list[Document]) -> str:
        """Generate an answer given query and retrieved contexts."""
        ...
```

Users implement whichever protocol matches their use case. The evaluator determines whether to call `generate()` via the `pipeline_mode` parameter (see §3.4).

#### EvalSample (immutable input)

```python
@dataclass(frozen=True)
class EvalSample:
    query_id: str                            # Stable identifier (BEIR query ID or index)
    query: str                               # The query text
    expected_answer: str | None = None       # Ground truth answer (None if retrieval-only)
    relevant_doc_ids: frozenset[str] = frozenset()  # Ground truth relevant document IDs
```

`EvalSample` is frozen — the evaluator never mutates it. Ground truth goes in, ground truth stays unchanged.

#### EvalResult (produced by evaluator)

```python
class ErrorStage(Enum):
    RETRIEVE = "retrieve"
    GENERATE = "generate"

@dataclass
class EvalResult:
    sample: EvalSample                               # Reference to input
    retrieved_docs: list[Document] = field(default_factory=list)
    generated_answer: str | None = None
    error: str | None = None                         # Non-None if pipeline failed on this sample
    error_stage: ErrorStage | None = None            # Which stage failed (None if no error)
```

`error_stage` distinguishes retrieval failures from generation failures. This matters because:
- A `RETRIEVE` error means the entire sample is invalid — all metrics should skip it.
- A `GENERATE` error means retrieval succeeded — retrieval metrics should still include this sample, only answer metrics skip it.

Separating input from output means the same `EvalSample` list can be safely passed to multiple `Evaluator.run()` calls (critical for Week 2 comparator).

#### Metric Protocol

```python
class Metric(Protocol):
    @property
    def name(self) -> str:
        """Unique metric name, must encode parameters (e.g., 'recall@5')."""
        ...

    def compute(self, results: list[EvalResult]) -> MetricResult:
        ...

@dataclass
class PerQueryScore:
    query_id: str
    score: float

@dataclass
class MetricResult:
    name: str                                    # Must match metric.name
    aggregate: float                             # Single summary score
    per_query: list[PerQueryScore]               # Per-sample breakdown, joinable by query_id
```

The evaluator validates that all metrics in a run produce unique `name` values — raises `ValueError` on collision.

**Metric filtering by error_stage:**
- Retrieval metrics skip results where `error_stage == RETRIEVE`. Results with `error_stage == GENERATE` are included (retrieval succeeded).
- Answer metrics (LLMJudge) skip results where `generated_answer is None` or `error is not None`.

#### EvalReport

```python
@dataclass
class EvalReport:
    metadata: EvalMetadata
    metrics: list[MetricResult]
    results: list[EvalResult]                    # Full per-sample data for the reporter

@dataclass
class EvalMetadata:
    timestamp: str                               # ISO 8601
    dataset_name: str
    num_samples: int
    num_failed: int                              # Samples with any error
    retrieval_k: int                             # Number of docs fetched per query
```

`retrieval_k` is the number of documents fetched via `pipeline.retrieve()` — distinct from the `k` parameter on individual retrieval metrics (which may differ).

### 3.3 Data Flow

```
  list[EvalSample]          Pipeline
  (frozen input)            (user-provided)
        │                        │
        ▼                        ▼
  ┌──────────────────────────────────────┐
  │  Evaluator.run()                     │
  │                                      │
  │  retrieval_k = max(metric k values)  │
  │  for sample in dataset:              │
  │    docs = pipeline.retrieve(query,k) │
  │    if pipeline_mode allows generate: │
  │      answer = pipeline.generate(..)  │
  │    results.append(EvalResult(...))   │
  └──────────────┬───────────────────────┘
                 │
                 ▼ list[EvalResult]
  ┌──────────────────────────────────────┐
  │  Validate metric name uniqueness     │
  │  for m in metrics:                   │
  │    m.compute(results) → MetricResult │
  └──────────────┬───────────────────────┘
                 │
                 ▼ EvalReport
  ┌──────────────────────────────────────┐
  │  JSONReporter.generate(report)       │──→ report.json
  └──────────────────────────────────────┘
```

### 3.4 Evaluator

```python
from typing import Literal

class Evaluator:
    def run(
        self,
        pipeline: RetrieverPipeline,
        dataset: list[EvalSample],
        metrics: list[Metric],
        k: int | None = None,
        pipeline_mode: Literal["retriever", "rag", "auto"] = "auto",
        dataset_name: str = "unknown",
    ) -> EvalReport:
        """Run pipeline on dataset, compute metrics, return report."""
```

**`pipeline_mode` parameter:**
- `"auto"` (default): Uses `isinstance(pipeline, RAGPipeline)` to detect whether `generate()` is available. Works for most cases.
- `"retriever"`: Never calls `generate()`, even if the pipeline has a `generate` method. Use when a pipeline incidentally has a `generate` attribute that shouldn't be called.
- `"rag"`: Always calls `generate()`. Raises `TypeError` if the pipeline doesn't have a `generate` method.

**`k` parameter:**
- If `k` is provided, use it as the retrieval depth.
- If `k` is `None`, derive from `max(m.k for m in metrics if hasattr(m, 'k'))`. If no metric has a `k` attribute, default to 5.
- Validate: `k >= max(m.k for m in metrics if hasattr(m, 'k'))` — raise `ValueError` if the retrieval depth is less than any metric's `k`. This prevents silent truncation where `RecallAtK(k=10)` is computed over only 5 retrieved docs.

The evaluator:
1. Resolves `k` and `pipeline_mode`
2. Validates metric name uniqueness upfront (raises `ValueError` on collision)
3. Validates `k >= max(metric.k)` (raises `ValueError` on mismatch)
4. Iterates over samples, calling `pipeline.retrieve()` and optionally `pipeline.generate()`
5. On per-sample failure: logs error, creates `EvalResult(error=str(e), error_stage=...)`, continues
6. Passes the `list[EvalResult]` to each metric
7. Assembles and returns `EvalReport`

### 3.5 Retrieval Metrics

All retrieval metrics compare `result.retrieved_docs` (by ID) against `result.sample.relevant_doc_ids`.

Filtering: skip results where `error_stage == RETRIEVE`. Include results where `error_stage == GENERATE` (retrieval was successful).

- **Recall@K**: |retrieved[:k] ∩ relevant| / |relevant| (0 if no relevant docs in ground truth)
- **Precision@K**: |retrieved[:k] ∩ relevant| / k
- **MRR**: 1 / rank_of_first_relevant_doc (0 if none found in retrieved[:k])

Each metric class takes `k` as a constructor parameter. The `name` property encodes it: `RecallAtK(k=5).name == "recall@5"`.

Note: metrics truncate `retrieved_docs` to their own `k`, even if the evaluator fetched more documents (e.g., evaluator fetches 10, `RecallAtK(k=5)` only looks at the first 5).

### 3.6 LLM-as-Judge (Answer Quality)

Thin wrapper around the Anthropic SDK (optional dependency — see §7):

```python
DEFAULT_JUDGE_MODEL = "claude-sonnet-4-20250514"

class LLMJudge:
    def __init__(self, model: str = DEFAULT_JUDGE_MODEL, api_key: str | None = None):
        # api_key defaults to ANTHROPIC_API_KEY env var
        # Raises ImportError with install instructions if anthropic is not installed
```

**Structured output via tool_use:** Uses the Anthropic API's tool-use feature to enforce a response schema:

```python
judge_tool = {
    "name": "submit_evaluation",
    "description": "Submit the evaluation score and reasoning",
    "input_schema": {
        "type": "object",
        "properties": {
            "score": {"type": "integer", "minimum": 1, "maximum": 5},
            "reasoning": {"type": "string"}
        },
        "required": ["score", "reasoning"]
    }
}
```

This eliminates free-text parsing entirely. The model is forced to call the tool with a valid JSON payload.

**Prompt structure:** System prompt defines the rubric (1-5 scale with descriptors). User message contains `(query, expected_answer, generated_answer)`. The model must call `submit_evaluation` with its judgment.

**When `expected_answer` is None:** LLMJudge skips the sample and excludes it from aggregation. A warning is logged on first occurrence: "LLMJudge requires expected_answer; skipping N samples without ground truth answers." This means LLMJudge is not useful for pure BEIR datasets — which is expected, since BEIR is retrieval-only. The E2E SciFact test will only exercise retrieval metrics; a separate test with custom data exercises the LLM judge.

**Rate limiting:** Simple retry with exponential backoff (max 3 retries). No parallelism in v1 — sequential API calls.

**Failure handling:** After retry exhaustion, the judge excludes that sample from aggregation (does not record a score) and logs a warning. A `judge_failures` count is tracked internally and logged at the end. This is consistent with how all other error paths handle failures — contaminating the mean with `score=0` would bias the aggregate downward and be indistinguishable from a genuinely poor answer.

### 3.7 BEIR Dataset Loader

`ir_datasets` is an **optional dependency** — installed via `pip install rageval[beir]`.

```python
def load_beir(dataset_name: str, split: str = "test") -> list[EvalSample]:
    """Load a BEIR dataset via ir_datasets, return as EvalSample list.

    Raises ImportError with install instructions if ir_datasets is not installed.
    """
```

Uses `ir_datasets` which handles download + caching. Converts to `EvalSample` by mapping:
- Query ID → `query_id`
- Query text → `query`
- Qrels → `relevant_doc_ids`
- `expected_answer` = None (BEIR is retrieval-only)

Custom datasets (always available, no extra deps):

```python
def load_custom(path: str) -> list[EvalSample]:
    """Load from a JSON file with schema:
    [{"query_id": "q1", "query": "...", "expected_answer": "...", "relevant_doc_ids": ["d1", ...]}]

    If query_id is omitted, uses array index as fallback.
    Logs a warning for any sample with both relevant_doc_ids empty AND expected_answer null
    (a sample with no ground truth is useless).
    """
```

### 3.8 JSON Report

```json
{
  "metadata": {
    "timestamp": "2026-04-03T12:00:00Z",
    "dataset_name": "scifact",
    "num_samples": 300,
    "num_failed": 2,
    "retrieval_k": 10
  },
  "aggregate": {
    "recall@5": 0.72,
    "recall@10": 0.85,
    "precision@5": 0.45,
    "mrr@10": 0.68,
    "answer_quality": 3.8
  },
  "per_query": [
    {
      "query_id": "q_1042",
      "query": "Does vitamin D prevent cancer?",
      "status": "success",
      "metrics": {
        "recall@5": 1.0,
        "recall@10": 1.0,
        "precision@5": 0.4,
        "mrr@10": 1.0,
        "answer_quality": 4
      },
      "retrieved_doc_ids": ["doc_123", "doc_456"],
      "generated_answer": "..."
    },
    {
      "query_id": "q_1043",
      "query": "...",
      "status": "error",
      "error": "Pipeline timeout after 30s",
      "error_stage": "retrieve",
      "metrics": {}
    },
    {
      "query_id": "q_1044",
      "query": "...",
      "status": "partial",
      "error": "Generation failed: context too long",
      "error_stage": "generate",
      "metrics": {
        "recall@5": 0.8,
        "recall@10": 1.0,
        "precision@5": 0.4,
        "mrr@10": 0.5
      },
      "retrieved_doc_ids": ["doc_789", "doc_012"]
    }
  ]
}
```

**Status derivation rule** (computed by the reporter from `EvalResult` fields):
```
error is None                      → "success"
error is not None, stage=RETRIEVE  → "error"    (all metrics skipped)
error is not None, stage=GENERATE  → "partial"  (retrieval metrics present, answer metrics absent)
```

## 4. Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Protocol classes (not ABC) | Structural typing — users don't need to inherit from our classes. `runtime_checkable` for evaluator dispatch. |
| Two protocols (`RetrieverPipeline` / `RAGPipeline`) | Clean separation. No need to inspect metric types to decide dispatch. |
| `pipeline_mode` parameter | Explicit override for `isinstance` dispatch edge cases (accidental `generate` methods, dynamic proxies). Default `"auto"` works for most users. |
| Immutable `EvalSample` + separate `EvalResult` | Prevents data contamination across runs. Critical for Week 2 comparator. |
| `ErrorStage` enum on `EvalResult` | Retrieval metrics can include samples where only generation failed. Without this, a generation error drops the sample from all metrics, biasing retrieval scores. |
| `query_id` on `EvalSample` | Stable join key for per-query reports, comparisons, and debugging. |
| Metric name uniqueness validation | Prevents silent overwrites in the aggregate dict. Fail fast, not silently. |
| `k` auto-derivation and validation | Prevents silent truncation where a metric's `k` exceeds the retrieval depth. |
| All heavy deps optional (`anthropic`, `ir_datasets`) | Core install is `numpy` only. Users pick what they need: `rageval[anthropic]`, `rageval[beir]`, or `rageval[all]`. |
| Structured output via tool_use | Eliminates brittle text parsing for LLM judge. Reliable structured responses. |
| LLMJudge skips `expected_answer=None` samples | Reference-free evaluation is a different rubric — don't silently switch. Warn and skip. |
| No ROUGE in v1 | Weak proxy for answer quality in RAG context. Adds deps for dubious value. |
| Synchronous pipeline interface | Simplicity for v1. `EvalResult` separation doesn't block future async path. |
| No CLI in v1 | Library-first. Users write a short Python script. CLI is sugar. |

## 5. Error Handling

- **Retrieval failure (per-sample):** If `retrieve()` raises, log the error, create `EvalResult(error=str(e), error_stage=RETRIEVE)`, continue. All metrics skip this sample.
- **Generation failure (per-sample):** If `generate()` raises, log the error, create `EvalResult(error=str(e), error_stage=GENERATE, retrieved_docs=docs)`, continue. Retrieval metrics still include this sample; answer metrics skip it.
- **LLM judge API failure:** Retry with exponential backoff (3 attempts). After exhaustion, exclude the sample from the answer metric's aggregation and log a warning. This is localized to the answer metric — does not affect the `EvalResult` error fields or retrieval metrics.
- **Dataset loading failures:** Raise immediately — no point continuing without data.
- **Metric name collision:** Raise `ValueError` before running the pipeline — fail fast.
- **`k` mismatch:** Raise `ValueError` if retrieval depth < max metric `k` — fail fast.

## 6. Testing Strategy

| Test | What it validates |
|------|-------------------|
| `test_retrieval.py` | Each retrieval metric with hand-crafted inputs. Edge cases: no relevant docs, all relevant, empty retrieval, error_stage=RETRIEVE excluded, error_stage=GENERATE included. |
| `test_answer.py` | LLM judge tool_use prompt construction, response extraction. Mock the Anthropic API client. Verify: samples with `expected_answer=None` are skipped. |
| `test_evaluator.py` | Full eval loop with a mock pipeline. Verifies: EvalResults produced correctly, EvalSamples NOT mutated, pipeline_mode dispatch, k auto-derivation, k validation, metric name uniqueness, pipeline errors produce correct error_stage, report structure correct. |
| `test_loader.py` | Custom dataset JSON loading (with and without query_id, warning on empty ground truth). BEIR loading with a small fixture (mocked ir_datasets). |
| `test_json_reporter.py` | Report generation from EvalReport. JSON structure matches §3.8. All three statuses (success, error, partial) handled correctly. |

## 7. Dependencies

**Runtime (core):**
- No runtime dependencies. Uses `statistics.mean` from stdlib for aggregation.

**Optional extras:**
- `rageval[anthropic]`: `anthropic` — Anthropic API client for LLM-as-judge
- `rageval[beir]`: `ir-datasets` — BEIR dataset loading and caching
- `rageval[all]`: all optional dependencies

**Dev:**
- `pytest` — Test framework
- `pytest-cov` — Coverage reporting

## 8. Public API Surface (Week 1)

```python
# Core
from rageval import Evaluator, EvalReport
from rageval.core.types import Document, EvalSample, EvalResult, MetricResult, PerQueryScore
from rageval.core.pipeline import RetrieverPipeline, RAGPipeline

# Metrics
from rageval.metrics import RecallAtK, PrecisionAtK, MRR, LLMJudge

# Data loading
from rageval.datasets import load_beir, load_custom

# Reporting
from rageval.report import JSONReporter
```

This is the entire public API. Everything else is internal.
