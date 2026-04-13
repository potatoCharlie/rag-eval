"""HTMLReporter — single-file, self-contained, screenshot-ready HTML output.

Design goals (do not drift from these without very good reason):

- **Single file.** Everything inline. No external CSS, no remote fonts, no JS
  dependency. Opens from ``file://``, copies into an email, attaches to a PR.
- **Dark mode default** with an auto light-mode variant via
  ``prefers-color-scheme`` so screenshots look good on either terminal theme.
- **Safe.** Every user-controlled string (query text, error, generated answer,
  doc ids, metric names) is HTML-escaped before interpolation. We deliberately
  do not accept HTML fragments from users.
- **No JavaScript required.** Collapsible per-query rows use the native
  ``<details>`` element. If a user wants interactivity later they can add it;
  we will not ship a webpack step for a library's default reporter.
- **Ordered by aggregate metric first.** The hero of the page is the
  metric cards — that's the screenshot. The per-query table is detail-on-demand.

This file is intentionally long because it hosts the stylesheet. Do not
split the CSS into an assets/ file: the whole point is "one file, paste
anywhere, works."
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Iterable

from rageval.compare import CompareReport, MetricDelta, QueryDelta
from rageval.core.types import (
    EvalReport,
    EvalResult,
    ErrorStage,
    MetricResult,
)

__all__ = ["HTMLCompareReporter", "HTMLReporter"]


# ======================================================================
# CSS — shipped inline in every report. Keep variable names stable; the
# comparator reuses them verbatim when it produces its side-by-side view.
# ======================================================================
_CSS = """
:root {
    color-scheme: dark light;
    --bg: #0a0a0b;
    --bg-elev: #151517;
    --bg-elev-2: #1f1f23;
    --fg: #f5f5f7;
    --fg-muted: #8e8e93;
    --fg-dim: #636369;
    --border: #2a2a2f;
    --accent: #10b981;
    --accent-dim: rgba(16, 185, 129, 0.15);
    --warn: #f59e0b;
    --warn-dim: rgba(245, 158, 11, 0.15);
    --danger: #ef4444;
    --danger-dim: rgba(239, 68, 68, 0.15);
    --info: #60a5fa;
    --mono: ui-monospace, "SF Mono", "JetBrains Mono", Menlo, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
}
@media (prefers-color-scheme: light) {
    :root {
        --bg: #fafafa;
        --bg-elev: #ffffff;
        --bg-elev-2: #f4f4f5;
        --fg: #0a0a0b;
        --fg-muted: #52525b;
        --fg-dim: #71717a;
        --border: #e4e4e7;
        --accent-dim: rgba(16, 185, 129, 0.12);
        --warn-dim: rgba(245, 158, 11, 0.12);
        --danger-dim: rgba(239, 68, 68, 0.1);
    }
}
* { box-sizing: border-box; }
html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--fg);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
}
.container {
    max-width: 1100px;
    margin: 0 auto;
    padding: 48px 32px 80px;
}
header.hero {
    display: flex;
    flex-direction: column;
    gap: 8px;
    margin-bottom: 40px;
    padding-bottom: 24px;
    border-bottom: 1px solid var(--border);
}
header.hero .eyebrow {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--fg-dim);
}
header.hero h1 {
    margin: 0;
    font-size: 32px;
    font-weight: 700;
    letter-spacing: -0.02em;
}
header.hero .meta {
    display: flex;
    flex-wrap: wrap;
    gap: 16px 28px;
    margin-top: 8px;
    color: var(--fg-muted);
    font-family: var(--mono);
    font-size: 12px;
}
header.hero .meta span strong {
    color: var(--fg);
    font-weight: 600;
}
section.metrics {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 12px;
    margin-bottom: 40px;
}
.metric-card {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 22px;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: var(--fg-muted); }
.metric-card .label {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--fg-dim);
    text-transform: lowercase;
    letter-spacing: 0.04em;
    margin-bottom: 6px;
}
.metric-card .value {
    font-family: var(--mono);
    font-size: 32px;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--fg);
    font-variant-numeric: tabular-nums;
}
.metric-card .value.good  { color: var(--accent); }
.metric-card .value.mid   { color: var(--warn); }
.metric-card .value.bad   { color: var(--danger); }
.metric-card .sub {
    margin-top: 6px;
    font-size: 11px;
    color: var(--fg-dim);
    font-family: var(--mono);
}
section.queries h2 {
    font-size: 14px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--fg-dim);
    margin: 0 0 16px;
}
.query-row {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: 10px;
    margin-bottom: 8px;
    overflow: hidden;
}
.query-row summary {
    display: flex;
    align-items: center;
    gap: 16px;
    padding: 14px 18px;
    cursor: pointer;
    list-style: none;
    user-select: none;
}
.query-row summary::-webkit-details-marker { display: none; }
.query-row summary::after {
    content: "⌃";
    color: var(--fg-dim);
    transition: transform 0.2s;
    margin-left: auto;
    font-family: var(--mono);
}
.query-row[open] summary::after { transform: rotate(180deg); }
.query-row .qid {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--fg-dim);
    min-width: 96px;
    flex-shrink: 0;
}
.query-row .qtext {
    flex: 1;
    color: var(--fg);
    font-size: 13px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    min-width: 0;
}
.chip {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    flex-shrink: 0;
}
.chip.success { background: var(--accent-dim); color: var(--accent); }
.chip.partial { background: var(--warn-dim); color: var(--warn); }
.chip.error   { background: var(--danger-dim); color: var(--danger); }
.query-row .detail {
    padding: 0 18px 18px;
    border-top: 1px solid var(--border);
    margin-top: 4px;
}
.query-row .detail-grid {
    display: grid;
    grid-template-columns: 140px 1fr;
    gap: 8px 20px;
    margin-top: 14px;
    font-size: 12px;
}
.query-row .detail-grid dt {
    color: var(--fg-dim);
    font-family: var(--mono);
    text-transform: lowercase;
}
.query-row .detail-grid dd {
    margin: 0;
    color: var(--fg);
    word-break: break-word;
}
.query-row .detail-grid dd.mono { font-family: var(--mono); font-size: 11px; }
.query-row .detail-grid dd.err  { color: var(--danger); }
.metric-bars {
    display: flex;
    flex-direction: column;
    gap: 4px;
    margin-top: 12px;
}
.metric-bar {
    display: grid;
    grid-template-columns: 110px 1fr 56px;
    gap: 10px;
    align-items: center;
    font-family: var(--mono);
    font-size: 11px;
}
.metric-bar .bar-label { color: var(--fg-dim); }
.metric-bar .bar-track {
    height: 6px;
    background: var(--bg-elev-2);
    border-radius: 3px;
    overflow: hidden;
}
.metric-bar .bar-fill {
    height: 100%;
    background: var(--accent);
    border-radius: 3px;
}
.metric-bar .bar-value {
    text-align: right;
    color: var(--fg);
    font-variant-numeric: tabular-nums;
}
footer {
    margin-top: 60px;
    padding-top: 20px;
    border-top: 1px solid var(--border);
    color: var(--fg-dim);
    font-family: var(--mono);
    font-size: 11px;
    text-align: center;
}
footer a { color: var(--fg-muted); text-decoration: none; }
footer a:hover { color: var(--fg); }

/* Comparator side-by-side view ------------------------------------ */
.compare-summary {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    margin-bottom: 40px;
}
.compare-card {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 22px;
}
.compare-card .label {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--fg-dim);
    margin-bottom: 10px;
}
.compare-card .values {
    display: flex;
    align-items: baseline;
    gap: 10px;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
}
.compare-card .values .base {
    font-size: 18px;
    color: var(--fg-muted);
    text-decoration: line-through;
}
.compare-card .values .arrow { color: var(--fg-dim); font-size: 14px; }
.compare-card .values .cand { font-size: 24px; color: var(--fg); font-weight: 600; }
.compare-card .delta {
    margin-top: 10px;
    font-family: var(--mono);
    font-size: 13px;
    font-weight: 600;
}
.compare-card .delta.up   { color: var(--accent); }
.compare-card .delta.down { color: var(--danger); }
.compare-card .delta.flat { color: var(--fg-dim); }
.compare-breakdown {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 22px;
    margin-bottom: 16px;
}
.compare-breakdown h3 {
    font-family: var(--mono);
    font-size: 13px;
    margin: 0 0 14px;
    color: var(--fg);
}
.bucket {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 10px;
    align-items: center;
}
.bucket .bucket-label {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--fg-dim);
    min-width: 90px;
}
.query-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 6px;
    background: var(--bg-elev-2);
    border: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 11px;
    color: var(--fg);
}
.query-pill .d.up   { color: var(--accent); }
.query-pill .d.down { color: var(--danger); }
.query-pill .d.flat { color: var(--fg-dim); }
.bucket-empty {
    color: var(--fg-dim);
    font-family: var(--mono);
    font-size: 11px;
}
.compare-warning {
    background: var(--warn-dim);
    border: 1px solid var(--warn);
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 16px;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--fg);
}
"""


# ======================================================================
# Public reporter
# ======================================================================
class HTMLReporter:
    """Render an ``EvalReport`` as a self-contained HTML document.

    Parameters
    ----------
    title:
        Optional title override. Defaults to the dataset name.
    """

    def __init__(self, *, title: str | None = None) -> None:
        self.title = title

    def to_html(self, report: EvalReport) -> str:
        title = self.title or f"RAGEval — {report.metadata.dataset_name}"
        title_safe = html.escape(title)
        hero = _render_hero(report)
        metric_cards = _render_metric_cards(report.metrics)
        queries = _render_query_rows(report)

        return (
            "<!doctype html>\n"
            '<html lang="en">\n'
            "<head>\n"
            '  <meta charset="utf-8">\n'
            '  <meta name="viewport" content="width=device-width,initial-scale=1">\n'
            f"  <title>{title_safe}</title>\n"
            f"  <style>{_CSS}</style>\n"
            "</head>\n"
            "<body>\n"
            '  <div class="container">\n'
            f"{hero}\n"
            f'    <section class="metrics">{metric_cards}</section>\n'
            f'    <section class="queries">\n'
            "      <h2>Per-query breakdown</h2>\n"
            f"{queries}\n"
            "    </section>\n"
            "    <footer>\n"
            "      generated by <strong>rageval</strong> — "
            '<a href="https://github.com/rageval/rageval">github.com/rageval/rageval</a>\n'
            "    </footer>\n"
            "  </div>\n"
            "</body>\n"
            "</html>\n"
        )

    def write(self, report: EvalReport, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_html(report), encoding="utf-8")
        return target


# ======================================================================
# Rendering helpers (pure, testable)
# ======================================================================
def _render_hero(report: EvalReport) -> str:
    md = report.metadata
    num_success = md.num_samples - md.num_failed
    lines = [
        '    <header class="hero">',
        '      <div class="eyebrow">Evaluation report</div>',
        f"      <h1>{html.escape(md.dataset_name)}</h1>",
        '      <div class="meta">',
        f"        <span>run <strong>{html.escape(md.timestamp)}</strong></span>",
        f"        <span>samples <strong>{md.num_samples}</strong></span>",
        f"        <span>successful <strong>{num_success}</strong></span>",
        f"        <span>failed <strong>{md.num_failed}</strong></span>",
        f"        <span>retrieval_k <strong>{md.retrieval_k}</strong></span>",
    ]
    if md.retrieve_latency is not None:
        r = md.retrieve_latency
        lines.append(
            f"        <span>retrieve p50/p95 "
            f"<strong>{r.p50_ms:.1f}ms / {r.p95_ms:.1f}ms</strong></span>"
        )
    if md.generate_latency is not None:
        g = md.generate_latency
        lines.append(
            f"        <span>generate p50/p95 "
            f"<strong>{g.p50_ms:.1f}ms / {g.p95_ms:.1f}ms</strong></span>"
        )
    lines.append("      </div>")
    lines.append("    </header>")
    return "\n".join(lines)


def _render_metric_cards(metrics: Iterable[MetricResult]) -> str:
    cards: list[str] = []
    for metric in metrics:
        tone, display = _classify_metric(metric)
        label = html.escape(metric.name)
        sub = f"n={len(metric.per_query)}"
        cards.append(
            '      <div class="metric-card">\n'
            f'        <div class="label">{label}</div>\n'
            f'        <div class="value {tone}">{display}</div>\n'
            f'        <div class="sub">{sub}</div>\n'
            "      </div>"
        )
    if not cards:
        return '      <div class="metric-card"><div class="label">no metrics</div></div>'
    return "\n".join(cards)


def _classify_metric(metric: MetricResult) -> tuple[str, str]:
    """Return a (tone-class, formatted-value) pair.

    Anything named ``answer_quality`` is assumed to be on a 1-5 Likert-ish
    scale; every other metric we assume is a 0-1 score. If the aggregate is
    outside the obvious 0-1 range we just render it raw without a tone class.
    """
    value = metric.aggregate
    is_likert = metric.name == "answer_quality"
    if is_likert:
        display = f"{value:.2f}"
        if value >= 4.0:
            return ("good", display)
        if value >= 3.0:
            return ("mid", display)
        return ("bad", display)
    # 0-1 metric
    display = f"{value:.3f}" if 0.0 <= value <= 1.0 else f"{value:.3f}"
    if value >= 0.7:
        return ("good", display)
    if value >= 0.4:
        return ("mid", display)
    return ("bad", display)


def _render_query_rows(report: EvalReport) -> str:
    metric_lookup = {
        m.name: {p.query_id: p.score for p in m.per_query}
        for m in report.metrics
    }
    rows = [_render_one_query(r, metric_lookup) for r in report.results]
    if not rows:
        return '      <div class="query-row"><summary>No samples in report.</summary></div>'
    return "\n".join(rows)


def _render_one_query(
    result: EvalResult,
    metric_lookup: dict[str, dict[str, float]],
) -> str:
    status = _status_for_result(result)
    chip_class = status
    qid = html.escape(result.sample.query_id)
    qtext = html.escape(result.sample.query)

    # Per-query metric scores (same join logic as JSONReporter).
    per_query_metrics: dict[str, float] = {}
    for metric_name, by_query in metric_lookup.items():
        if result.sample.query_id in by_query:
            per_query_metrics[metric_name] = by_query[result.sample.query_id]

    detail = _render_query_detail(result, per_query_metrics)

    return (
        '      <details class="query-row">\n'
        "        <summary>\n"
        f'          <span class="qid">{qid}</span>\n'
        f'          <span class="qtext">{qtext}</span>\n'
        f'          <span class="chip {chip_class}">{status}</span>\n'
        "        </summary>\n"
        f'        <div class="detail">{detail}</div>\n'
        "      </details>"
    )


def _status_for_result(result: EvalResult) -> str:
    if result.error is None:
        return "success"
    if result.error_stage is ErrorStage.RETRIEVE:
        return "error"
    if result.error_stage is ErrorStage.GENERATE:
        return "partial"
    return "error"


def _render_query_detail(
    result: EvalResult,
    per_query_metrics: dict[str, float],
) -> str:
    parts: list[str] = []

    # Metric bars — the main "at-a-glance" visual inside a row.
    if per_query_metrics:
        bars: list[str] = []
        for name, score in per_query_metrics.items():
            bars.append(_render_metric_bar(name, score))
        parts.append(
            '<div class="metric-bars">' + "".join(bars) + "</div>"
        )

    # Detail grid.
    grid: list[str] = []

    def row(label: str, value: str, *, klass: str = "") -> None:
        grid.append(
            f'<dt>{html.escape(label)}</dt>'
            f'<dd class="{klass}">{value}</dd>'
        )

    row("query", html.escape(result.sample.query))
    if result.sample.expected_answer is not None:
        row("expected", html.escape(result.sample.expected_answer))
    if result.generated_answer is not None:
        row("generated", html.escape(result.generated_answer))
    if result.retrieved_docs:
        doc_ids = ", ".join(html.escape(d.id) for d in result.retrieved_docs)
        row("retrieved", doc_ids, klass="mono")
    if result.sample.relevant_doc_ids:
        doc_ids = ", ".join(html.escape(d) for d in sorted(result.sample.relevant_doc_ids))
        row("relevant", doc_ids, klass="mono")
    if result.error is not None:
        row("error", html.escape(result.error), klass="err")
        if result.error_stage is not None:
            row("stage", html.escape(result.error_stage.value), klass="mono err")
    if result.retrieve_latency_ms is not None:
        row("retrieve ms", f"{result.retrieve_latency_ms:.1f}", klass="mono")
    if result.generate_latency_ms is not None:
        row("generate ms", f"{result.generate_latency_ms:.1f}", klass="mono")

    if grid:
        parts.append('<dl class="detail-grid">' + "".join(grid) + "</dl>")

    return "".join(parts)


def _render_metric_bar(name: str, score: float) -> str:
    name_safe = html.escape(name)
    is_likert = name == "answer_quality"
    if is_likert:
        # 1..5 → fill fraction
        fill = max(0.0, min(1.0, (score - 1.0) / 4.0)) * 100.0
        value_str = f"{score:.2f}"
    else:
        fill = max(0.0, min(1.0, score)) * 100.0
        value_str = f"{score:.3f}"
    return (
        '<div class="metric-bar">'
        f'<span class="bar-label">{name_safe}</span>'
        '<div class="bar-track">'
        f'<div class="bar-fill" style="width: {fill:.1f}%"></div>'
        "</div>"
        f'<span class="bar-value">{value_str}</span>'
        "</div>"
    )


# The type: ignore is purely for IDEs — we import Any above to keep the
# file stdlib-only.
_ = Any


# ======================================================================
# HTMLCompareReporter — side-by-side diff view
# ======================================================================
class HTMLCompareReporter:
    """Render a ``CompareReport`` as a single-file HTML diff.

    Headline is the aggregate delta per metric (same card grid as the single
    report, but showing baseline → candidate with a signed delta). Below that,
    each metric gets an improved/regressed/flat breakdown so reviewers can
    jump straight to the queries that moved.
    """

    def __init__(self, *, title: str | None = None) -> None:
        self.title = title

    def to_html(self, report: CompareReport) -> str:
        title = self.title or (
            f"RAGEval diff — {report.baseline_dataset} → {report.candidate_dataset}"
        )
        title_safe = html.escape(title)
        hero = _render_compare_hero(report)
        summary_cards = _render_compare_summary(report.metric_deltas)
        warnings = _render_compare_warnings(report)
        breakdowns = _render_compare_breakdowns(report.metric_deltas)

        return (
            "<!doctype html>\n"
            '<html lang="en">\n'
            "<head>\n"
            '  <meta charset="utf-8">\n'
            '  <meta name="viewport" content="width=device-width,initial-scale=1">\n'
            f"  <title>{title_safe}</title>\n"
            f"  <style>{_CSS}</style>\n"
            "</head>\n"
            "<body>\n"
            '  <div class="container">\n'
            f"{hero}\n"
            f"{warnings}"
            f'    <section class="compare-summary">{summary_cards}</section>\n'
            f'    <section class="compare-breakdowns">{breakdowns}</section>\n'
            "    <footer>\n"
            "      generated by <strong>rageval</strong> — "
            '<a href="https://github.com/rageval/rageval">github.com/rageval/rageval</a>\n'
            "    </footer>\n"
            "  </div>\n"
            "</body>\n"
            "</html>\n"
        )

    def write(self, report: CompareReport, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_html(report), encoding="utf-8")
        return target


def _render_compare_hero(report: CompareReport) -> str:
    return (
        '    <header class="hero">\n'
        '      <div class="eyebrow">Evaluation diff</div>\n'
        f"      <h1>{html.escape(report.baseline_dataset)} "
        f"→ {html.escape(report.candidate_dataset)}</h1>\n"
        '      <div class="meta">\n'
        f"        <span>baseline <strong>{html.escape(report.baseline_timestamp)}</strong></span>\n"
        f"        <span>candidate <strong>{html.escape(report.candidate_timestamp)}</strong></span>\n"
        f"        <span>metrics compared <strong>{len(report.metric_deltas)}</strong></span>\n"
        "      </div>\n"
        "    </header>"
    )


def _render_compare_warnings(report: CompareReport) -> str:
    warnings: list[str] = []
    if report.only_in_baseline:
        warnings.append(
            "metrics only in baseline: "
            + html.escape(", ".join(report.only_in_baseline))
        )
    if report.only_in_candidate:
        warnings.append(
            "metrics only in candidate: "
            + html.escape(", ".join(report.only_in_candidate))
        )
    if report.missing_in_baseline:
        warnings.append(
            f"{len(report.missing_in_baseline)} query(ies) missing in baseline"
        )
    if report.missing_in_candidate:
        warnings.append(
            f"{len(report.missing_in_candidate)} query(ies) missing in candidate"
        )
    if not warnings:
        return ""
    inner = "".join(f'<div class="compare-warning">{w}</div>' for w in warnings)
    return f"    {inner}\n"


def _render_compare_summary(deltas: list[MetricDelta]) -> str:
    if not deltas:
        return '      <div class="compare-card"><div class="label">no shared metrics</div></div>'
    cards: list[str] = []
    for delta in deltas:
        cards.append(_render_compare_card(delta))
    return "\n".join(cards)


def _render_compare_card(delta: MetricDelta) -> str:
    is_likert = delta.name == "answer_quality"
    fmt = (lambda x: f"{x:.2f}") if is_likert else (lambda x: f"{x:.3f}")
    base_str = fmt(delta.baseline_aggregate)
    cand_str = fmt(delta.candidate_aggregate)
    d = delta.aggregate_delta
    if d > _COMPARE_EPSILON:
        tone = "up"
        sign = "+"
    elif d < -_COMPARE_EPSILON:
        tone = "down"
        sign = ""  # negative sign comes from the number itself
    else:
        tone = "flat"
        sign = "±"
    delta_str = f"{sign}{fmt(d)}" if tone != "flat" else f"{sign}{fmt(0.0)}"
    return (
        '      <div class="compare-card">\n'
        f'        <div class="label">{html.escape(delta.name)}</div>\n'
        '        <div class="values">\n'
        f'          <span class="base">{base_str}</span>\n'
        '          <span class="arrow">→</span>\n'
        f'          <span class="cand">{cand_str}</span>\n'
        "        </div>\n"
        f'        <div class="delta {tone}">{delta_str}</div>\n'
        "      </div>"
    )


def _render_compare_breakdowns(deltas: list[MetricDelta]) -> str:
    if not deltas:
        return ""
    return "\n".join(_render_compare_breakdown(d) for d in deltas)


def _render_compare_breakdown(delta: MetricDelta) -> str:
    return (
        '      <div class="compare-breakdown">\n'
        f'        <h3>{html.escape(delta.name)}</h3>\n'
        f'        {_render_bucket("improved", delta.improved, tone="up")}\n'
        f'        {_render_bucket("regressed", delta.regressed, tone="down")}\n'
        f'        {_render_bucket("flat", delta.flat, tone="flat")}\n'
        "      </div>"
    )


def _render_bucket(label: str, items: list[QueryDelta], *, tone: str) -> str:
    if not items:
        return (
            f'<div class="bucket"><span class="bucket-label">{label}</span>'
            f'<span class="bucket-empty">none</span></div>'
        )
    is_likert_unknown = False  # we don't know the metric scale here; use .3f
    pills: list[str] = []
    for q in items:
        delta_val = q.delta if q.delta is not None else 0.0
        sign = "+" if delta_val > 0 else ""
        pills.append(
            '<span class="query-pill">'
            f"{html.escape(q.query_id)}"
            f'<span class="d {tone}">{sign}{delta_val:.3f}</span>'
            "</span>"
        )
    return (
        f'<div class="bucket"><span class="bucket-label">{label}</span>'
        + "".join(pills)
        + "</div>"
    )


_COMPARE_EPSILON = 1e-9
