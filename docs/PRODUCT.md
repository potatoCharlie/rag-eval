# RAGEval — Product Plan

*Author: Penny (PM). Date: 2026-04-10.*

## 1. Week 1 Retro

### Shipped vs §2 scope

| Spec §2 item                          | Status | Notes                                  |
|---------------------------------------|--------|----------------------------------------|
| Core eval loop                        | Done   | `Evaluator.run`, per-sample isolation  |
| Recall@K / Precision@K / MRR          | Done   | Set-dedup, asymmetric error filtering  |
| LLM-as-judge (Anthropic)              | Done   | tool_use structured output, retries    |
| JSON report (aggregate + per-query)   | Done   | 3 statuses: success / partial / error  |
| BEIR loader (optional `ir_datasets`)  | Done   | Lazy import, gated extra               |
| Custom JSON loader                    | Done   | Bonus — not strictly in §2             |
| E2E SciFact test                      | **Cut**| Replaced by `examples/e2e_mock.py` toy run. SciFact never actually exercised against a real retriever. |

### Quality gates
- **Tests:** 119 passing, 0.14s wall (`pytest -q`).
- **Coverage:** 98% (449 stmts, 7 miss). Only gaps: 2 Protocol ellipsis lines, a `DEFAULT_JUDGE_MODEL` branch, one reporter branch-coverage edge.
- **E2E smoke:** `examples/e2e_mock.py` runs clean; `report.json` demonstrates success + `error_stage=retrieve` paths. No `partial` row exercised — gap worth closing.
- **Review findings from CLAUDE.md rules:** 10 non-obvious invariants encoded as regression tests (bool-vs-int, dedup, flag reset, asymmetric filtering, etc.). This is unusually good for week 1.

### What went well
- Ruthless scope discipline — zero runtime deps on core, everything else behind extras.
- Asymmetric error-stage handling was designed in, not bolted on — unblocks the comparator.
- Contract-in-docstring culture: every module cross-refs the spec.

### What didn't
- **No real dataset was ever run.** §2 promised a SciFact E2E; we have a toy corpus instead. We don't actually know if we're faster or slower than Ragas on 300 queries.
- **LLMJudge is untested against a live API.** All tests use `FakeAnthropicClient`. First real call will find a bug.
- **Zero users.** No README badge, no PyPI release, no `pip install rageval` yet. The library exists; the product doesn't.

## 2. Positioning

**Elevator pitch:** RAGEval is the zero-dependency, pipeline-agnostic RAG evaluation library for engineers who want per-query debuggability without inheriting a framework.

**Target user for Week 2:** *Maya, a senior ML engineer at a 30-person B2B SaaS, owns a hybrid-search RAG feature shipped on an in-house FastAPI + pgvector stack. She has ~500 labeled (query, relevant_doc_ids, expected_answer) rows in a spreadsheet. She tried Ragas, bounced off the LangChain coupling and the opaque "faithfulness" score, and currently runs a hand-rolled Python script that prints Recall@5.* Her use case: **"I changed my chunking strategy; did retrieval get better or worse, and on which queries?"**

**Differentiation:**
- **vs Ragas** — no LangChain/LlamaIndex import graph, no hidden LLM calls for retrieval metrics, protocol-based (bring your own retriever in 8 lines), transparent per-query breakdown.
- **vs TruLens** — no instrumentation/tracing overhead, no dashboard to host, runs in CI in <1s.
- **vs DeepEval** — narrower and honest. We don't claim 14 metrics; we claim 4 that we actually trust.
- **vs LangSmith evals** — fully local, no SaaS, no vendor lock-in, works offline.

**Honest weaknesses right now:**
- No faithfulness/groundedness metric. For many users this is *the* metric.
- No OpenAI judge. Anthropic-only is a non-starter for shops with OpenAI commits.
- No CLI. "Write a Python script" is a friction wall for non-library-authors.
- No comparator — so we can't actually answer Maya's use case above yet.
- Reference-free eval is unsupported (LLMJudge skips `expected_answer=None`).

## 3. Week 2 Roadmap (1-week sprint)

### P0 — Comparator (run diffing)
- **Why now:** Without it, RAGEval can't answer "did my change help?" — the #1 question.
- **User story:** As Maya, I want to run my eval before and after a chunking change and see per-query deltas.
- **Acceptance criteria:**
  - New `rageval.compare.compare_reports(a: EvalReport, b: EvalReport) -> ComparisonReport`.
  - Aggregate deltas per metric (absolute + %).
  - Per-query join on `query_id`; flags regressions (metric dropped > configurable epsilon).
  - Handles asymmetric sample sets (warn on missing `query_id` on either side).
  - Serializable to JSON; round-trip tested.
- **Size:** M. **Dependencies:** none — `EvalSample` immutability already supports this.

### P0 — HTML reporter
- **Why now:** JSON is illegible to non-engineers; screenshots sell the tool.
- **User story:** As Maya, I want to share a single-file HTML report with my PM that shows aggregate + top regressed queries.
- **Acceptance criteria:**
  - `HTMLReporter().write(report, path)` — single self-contained `.html`, no external assets.
  - Renders aggregate table, per-query sortable table, expandable retrieved docs.
  - Also renders `ComparisonReport` with color-coded deltas.
  - No new runtime deps (use stdlib `string.Template` or f-strings, not Jinja).
  - Golden-file snapshot test.
- **Size:** M. **Dependencies:** Comparator (for the diff view).

### P0 — Latency tracking
- **Why now:** Retrieval quality without latency is half the story; CI needs both bars.
- **User story:** As Maya, I want p50/p95 retrieve and generate latency per run so I can catch perf regressions.
- **Acceptance criteria:**
  - `EvalResult` gains `retrieve_ms: float | None`, `generate_ms: float | None` (timed around the pipeline calls in the evaluator).
  - `EvalMetadata` gains `latency_p50_ms`, `latency_p95_ms` for retrieve and generate.
  - JSON + HTML reporters surface them.
  - Zero impact when the pipeline raises (timing captured before error path).
  - Regression test on a mock pipeline with `time.sleep` monkeypatched.
- **Size:** S. **Dependencies:** none; touches evaluator + types + reporters.

### P1 — OpenAI judge provider
- **Why now:** Ragas compatibility floor. Unlocks ~half the target market.
- **User story:** As a user with an OpenAI key and no Anthropic account, I want `LLMJudge(provider="openai")` to just work.
- **Acceptance criteria:**
  - `rageval[openai]` extra; lazy import inside `LLMJudge.__init__`.
  - Uses OpenAI's structured-output (`response_format={"type": "json_schema"}`), not tool-calling, to keep parity with our Anthropic tool_use approach.
  - Same `_extract_score` contract; same retry semantics; same bool-rejection guard.
  - `FakeOpenAIClient` fixture parallels `FakeAnthropicClient`.
  - Documented in README alongside Anthropic quickstart.
- **Size:** M. **Dependencies:** none.

### P1 — Ragas-migration guide + PyPI 0.2.0 release
- **Why now:** The product doesn't exist until you can `pip install` it. The migration guide is the single highest-leverage adoption asset.
- **User story:** As a Ragas user, I want a 5-step guide to port my eval script so I can try RAGEval in 10 minutes.
- **Acceptance criteria:**
  - `docs/migrating-from-ragas.md` — 5 numbered steps, side-by-side code, exact import diffs, Pros/Cons box.
  - Linked from top of README, above "Install".
  - `0.2.0` tagged and published to PyPI (or TestPyPI if we're gun-shy).
  - GH Actions CI runs pytest on push.
  - README gets a tests + coverage badge.
- **Size:** S. **Dependencies:** comparator + HTML reporter must be in the release.

**Everything below P1 is cut from Week 2** — see §5.

## 4. Risk Register

| # | Risk | Likelihood | Impact | Mitigation |
|---|------|-----------|--------|------------|
| 1 | **"Why not Ragas?" has no real answer.** Without faithfulness + live-API validation, a senior engineer will bounce in 5 minutes. | H | H | Ship migration guide w/ brutal honesty; run live LLMJudge call against real Anthropic API this sprint; schedule faithfulness metric for Week 3. |
| 2 | **LLMJudge has never hit a real API.** First user will find serialization/schema drift. | H | M | Day 1 of Week 2: run `e2e_mock.py` variant with real `ANTHROPIC_API_KEY` and commit the blessed output. Gate PyPI release on this. |
| 3 | **Latency tracking invalidates `EvalResult` immutability assumptions in user code.** | M | M | Add fields as `None`-defaulted; document that `EvalResult` is *not* frozen (only `EvalSample` is); add a test that `compare_reports` works on reports from pre- and post-upgrade schemas. |
| 4 | **OpenAI API surface drift** — `response_format` / structured outputs have shifted twice in 2025. | M | M | Pin `openai>=1.50` minimum in the extra; smoke-test against real API; write the adapter thin so swapping is easy. |
| 5 | **Adoption risk: we ship a tree falling in a forest.** No launch plan = no users = no feedback = wrong Week 3. | H | H | Week 2 must include: PyPI release, HN "Show HN" draft, 3 cold DMs to RAG-eval Twitter voices, and a screenshot of the HTML comparator in README. |

## 5. Backlog (out of Weeks 1 & 2)

**Metrics**
- Faithfulness / groundedness metric (claim-level, LLM-graded against contexts).
- Context relevance / context precision (Ragas parity).
- Reference-free LLM judge rubric (when `expected_answer is None`).
- Answer semantic similarity via embeddings (local sentence-transformers, optional extra).
- nDCG@K, Hit@K.

**Providers & infra**
- Local-LLM judge via Ollama / llama.cpp.
- Async pipeline interface + parallel sample evaluation (2-3x throughput).
- Caching layer for judge calls keyed by `(query_id, model, prompt_hash)`.
- Cost tracking (tokens in/out per judge run, $$ estimate).

**DX & adoption**
- CLI: `rageval run config.yaml`, `rageval compare a.json b.json`.
- GitHub Action: comment eval delta on PRs.
- pytest plugin: `@pytest.mark.rageval` with budget assertions.
- Real SciFact E2E (honor the original §2 promise).
- Streamlit-free dashboard for comparing >2 runs.
- Docs site (mkdocs-material), versioned.

**Dataset tooling**
- HuggingFace datasets loader.
- Dataset linter (empty ground truth, duplicate query_ids, suspicious answers).
- Synthetic eval-set generation from a corpus.

## 6. Open Questions for the CEO

1. **Anthropic-first or OpenAI-first for the judge?** I've ranked OpenAI as P1 this week, but if you believe the target user is OpenAI-shop-by-default, it should be P0 and we cut Ragas-migration guide. Which is it?
2. **PyPI now or PyPI after faithfulness?** Releasing 0.2.0 without a faithfulness metric means we ship a product that loses the feature comparison with Ragas on the README table. Do we ship honest-and-narrow in Week 2, or hold until Week 3?
3. **Who pays for the live-API eval budget?** Running real LLMJudge tests in CI costs money. Do we set up an `ANTHROPIC_API_KEY` secret and a $20/month budget, or keep CI mock-only and run live tests manually on release?
4. **Is component-level retrieval eval actually the wedge, or is it CI-integration?** My Week 2 plan assumes the wedge is "per-query debuggability." If the real wedge is "eval gate in PR CI," the roadmap reorders: GH Action becomes P0, HTML reporter becomes P1.
5. **Are we comfortable saying "Anthropic-only, on purpose" in the README for 2 weeks?** This is a positioning bet, not a tech call — I want your explicit sign-off before I write that sentence.
