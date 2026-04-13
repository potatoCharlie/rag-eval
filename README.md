# RAGEval

[![CI](https://github.com/rageval/rageval/actions/workflows/ci.yml/badge.svg)](https://github.com/rageval/rageval/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Coverage: 99%](https://img.shields.io/badge/coverage-99%25-brightgreen.svg)](#development)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rageval/rageval/blob/main/examples/quickstart.ipynb)

**Component-aware evaluation for RAG systems.** Know whether it's your retriever or your generator that's holding you back — in one command, zero config, zero cloud.

```bash
pip install rageval
```

```python
from rageval import Evaluator
from rageval.datasets import load_custom
from rageval.metrics import RecallAtK, MRR
from rageval.report import HTMLReporter

report = Evaluator().run(
    pipeline=MyRAGPipeline(),
    dataset=load_custom("eval.json"),
    metrics=[RecallAtK(k=5), MRR(k=10)],
)
HTMLReporter().write(report, "report.html")
```

→ **[See a live report](docs/demo/report.html)** · **[See a diff between two runs](docs/demo/compare.html)** · **[See a real BEIR/SciFact run](docs/demo/beir_scifact.html)**

---

## Why another eval library?

Every RAG library ships a magic "score" and calls it a day. When the number drops, you have no idea whether your retriever is broken, your generator is hallucinating, or both. RAGEval is built around the belief that **the interesting bugs in RAG live between components**, and you cannot debug what you cannot separate.

- **Per-query, per-stage breakdowns.** Every metric tells you which queries moved and why. Retrieval failures are distinguished from generation failures so you can assign blame correctly.
- **Comparator built in.** Run RAGEval on your old retriever and your new one, diff the reports, see which queries improved and which regressed — with per-metric deltas and sign buckets.
- **Bring-your-own pipeline.** A `Protocol` with a single `retrieve(query, k)` method. No framework lock-in, no adapters, no "RAGEval-compatible" requirement. Works with LangChain, LlamaIndex, raw HTTP, whatever.
- **Gorgeous self-contained HTML reports.** Dark mode by default, light mode via `prefers-color-scheme`, zero external assets. Open from `file://`, paste into an email, attach to a PR.
- **Zero runtime dependencies for the core install.** The whole library runs on the Python stdlib. Optional extras: `[anthropic]` for LLM-as-judge, `[beir]` for BEIR dataset loading.

## What you get out of the box

| Category | Metrics |
|---|---|
| **Retrieval** | `RecallAtK`, `PrecisionAtK`, `MRR`, `NDCGAtK`, `MAPAtK` |
| **Answer quality** | `LLMJudge` (Anthropic Claude, tool-use structured output) |
| **Reporters** | `JSONReporter`, `HTMLReporter`, `HTMLCompareReporter` |
| **Datasets** | `load_custom(path.json)`, `load_beir("scifact")` (BEIR via `ir_datasets`) |
| **Diffing** | `Comparator.diff(baseline, candidate) -> CompareReport` |

All metrics return both an aggregate and **per-query scores joinable by `query_id`**, so you can slice by anything — query type, doc source, user cohort — without RAGEval needing to know about your taxonomy.

## A closer look at component awareness

Retrieval failed on a query? Its answer metric is skipped (not zeroed) and the row is reported as `error`.
Generation failed but retrieval succeeded? Retrieval metrics still score it, the row is reported as `partial`, and the failure is visible in the report.
Everything succeeded? `success`. You always know exactly why a number is what it is.

```python
# In your report.json:
{
  "per_query": [
    {"query_id": "q1", "status": "success", "metrics": {"recall@5": 1.0, "mrr@5": 1.0}},
    {"query_id": "q2", "status": "partial", "metrics": {"recall@5": 1.0},
     "error": "LLM exploded", "error_stage": "generate"},
    {"query_id": "q3", "status": "error", "metrics": {},
     "error": "connection timed out", "error_stage": "retrieve"}
  ]
}
```

## Comparator — the "did I ship a regression?" tool

```python
from rageval import Comparator
from rageval.report import HTMLCompareReporter

baseline = Evaluator().run(pipeline=old_retriever, dataset=dataset, metrics=metrics)
candidate = Evaluator().run(pipeline=new_retriever, dataset=dataset, metrics=metrics)

diff = Comparator().diff(baseline, candidate)
HTMLCompareReporter().write(diff, "compare.html")
```

You get:
- Aggregate deltas per metric with sign-coded color (green up, red down, grey flat)
- Per-query improved/regressed/flat buckets so you can jump straight to the rows that moved
- Warnings when metrics or query ids don't line up between the two runs (catches silent dataset drift)

→ **[View an example diff](docs/demo/compare.html)**

## Installing

```bash
pip install rageval                  # core only (stdlib, no runtime deps)
pip install 'rageval[anthropic]'     # + LLM-as-judge (Anthropic Claude)
pip install 'rageval[beir]'          # + BEIR dataset loading via ir_datasets
pip install 'rageval[all]'           # everything
```

## Full quickstart

```python
from rageval import Evaluator
from rageval.datasets import load_custom
from rageval.metrics import RecallAtK, PrecisionAtK, MRR, LLMJudge
from rageval.report import HTMLReporter, JSONReporter

class MyRAGPipeline:
    def retrieve(self, query: str, k: int = 5):
        ...  # return list[Document]

    def generate(self, query: str, contexts):
        ...  # return a str

dataset = load_custom("eval_data.json")

metrics = [
    RecallAtK(k=5),
    PrecisionAtK(k=5),
    MRR(k=10),
    LLMJudge(),  # requires [anthropic] extra + ANTHROPIC_API_KEY
]

report = Evaluator().run(
    pipeline=MyRAGPipeline(),
    dataset=dataset,
    metrics=metrics,
    dataset_name="my-rag-v2",
)

JSONReporter().write(report, "report.json")
HTMLReporter().write(report, "report.html")
```

## Dataset format

A custom dataset is a JSON array. Each row is an object:

```json
[
  {
    "query_id": "q1",
    "query": "Does vitamin D prevent cancer mortality?",
    "expected_answer": "Vitamin D supplementation shows modest reduction in cancer mortality risk.",
    "relevant_doc_ids": ["d_vitd_cancer"]
  }
]
```

Only `query` is required. `query_id` defaults to the row index. `expected_answer` is required by `LLMJudge`. `relevant_doc_ids` is required by retrieval metrics.

For BEIR benchmarks, use `load_beir("scifact")` — RAGEval lazily imports `ir_datasets` so the core install stays dep-free.

## Where this fits vs. the alternatives

| | RAGEval | Ragas | TruLens | DeepEval |
|---|---|---|---|---|
| Zero runtime deps (core) | ✅ | ❌ | ❌ | ❌ |
| Pipeline protocol (BYO retriever/generator) | ✅ | ✅ | ✅ | partial |
| Per-query error isolation w/ stage | ✅ | ❌ | partial | ❌ |
| Component-aware metric filtering | ✅ | ❌ | ❌ | ❌ |
| Built-in diff/compare tool | ✅ | ❌ | ❌ | ❌ |
| Self-contained HTML reports | ✅ | ❌ | dashboard | ❌ |
| Runs fully local | ✅ | ✅ | ✅ | ✅ |

(Built for people who want a single Python library they can `pip install` and start using in five minutes, not a framework with its own opinions about tracing, spans, and service meshes.)

## CLI — zero-script path

For the impatient, there's a `rageval eval` command that takes a dataset, a
pipeline factory, and a metric list, and writes an HTML + JSON report:

```bash
pip install rageval
rageval eval \
    --dataset ./eval.json \
    --pipeline mymod.retrievers:MyRetriever \
    --metrics recall@5,precision@5,mrr@10,ndcg@10 \
    --output ./report.html
```

The `--pipeline` argument is a `module:ClassName` spec — RAGEval imports the
module at runtime and instantiates the class with no arguments. Bring your own
factory module if your retriever needs configuration.

## Real benchmark numbers

The `examples/e2e_beir.py` script runs a deliberately naive token-overlap retriever against the full **[BEIR/SciFact](https://github.com/beir-cellar/beir)** test split (300 judged queries, 5 183 corpus documents) and produces this report:

| Metric | Score |
|---|---|
| `recall@10`    | 0.503 |
| `ndcg@10`      | 0.392 |
| `mrr@10`       | 0.363 |
| `map@10`       | 0.353 |
| `precision@10` | 0.055 |

Retrieval latency: mean 2.7ms, p50 2.6ms, p95 6.0ms across 300 queries.

These are the numbers your real retriever should beat by a lot — SciFact on a proper BM25 implementation typically clears `recall@10 ≈ 0.70`, and dense retrievers push that higher. The point of shipping this example is to prove RAGEval works on real public benchmarks, not just toy datasets, and to give you a working template to swap your own retriever into. Full report: **[docs/demo/beir_scifact.html](docs/demo/beir_scifact.html)**.

## Running the demos

```bash
python examples/e2e_mock.py      # writes examples/output/report.json + report.html
python -m examples.e2e_compare   # writes examples/output/compare.html
python examples/e2e_beir.py      # real BEIR/SciFact run — needs [beir] extra
```

The committed demo artifacts live in `docs/demo/`.

## Development

```bash
pip install -e '.[dev]'
pytest -q --cov=rageval
```

At time of writing: 241 tests, 99% branch coverage.

## Design doc

The full MVP design is at `docs/superpowers/specs/2026-04-03-rageval-mvp-design.md`. It explains the type system, the pipeline protocols, the error-handling contract, and the JSON report schema. Start there if you want to contribute a metric or a reporter.

## License

MIT.
