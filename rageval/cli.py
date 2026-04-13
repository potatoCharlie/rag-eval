"""Command-line interface — the five-second demo path.

The CLI is deliberately tiny: it exists so a newcomer can go from
``pip install rageval`` to a rendered HTML report without writing a Python
script. Anything more ambitious belongs in a user's own script that imports
the library directly.

Usage::

    rageval eval \\
        --dataset ./eval.json \\
        --pipeline mymod.retrievers:MyRetriever \\
        --metrics recall@5,precision@5,mrr@10,ndcg@10 \\
        --output ./report.html

The ``--pipeline`` argument is a ``module:ClassName`` spec that the CLI
imports at runtime. The referenced class is instantiated with no arguments
— if your retriever needs configuration, construct it in a small factory
module and point ``--pipeline`` at a callable there, or just write a
five-line script instead.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any

from rageval.compare import Comparator
from rageval.core.evaluator import Evaluator
from rageval.datasets.loader import load_custom
from rageval.metrics.retrieval import MAPAtK, MRR, NDCGAtK, PrecisionAtK, RecallAtK
from rageval.report.html_reporter import HTMLCompareReporter, HTMLReporter
from rageval.report.json_reporter import JSONReporter, load_json_report

__all__ = ["main"]


_METRIC_CONSTRUCTORS: dict[str, Any] = {
    "recall": RecallAtK,
    "precision": PrecisionAtK,
    "mrr": MRR,
    "ndcg": NDCGAtK,
    "map": MAPAtK,
}


def _parse_metric_spec(spec: str) -> Any:
    """Parse a single metric spec like ``recall@5`` into a metric instance."""
    if "@" not in spec:
        raise ValueError(
            f"Invalid metric spec {spec!r}: expected ``name@k`` "
            f"(e.g. recall@5, mrr@10, ndcg@10)"
        )
    name, _, k_str = spec.partition("@")
    name = name.strip().lower()
    try:
        k = int(k_str)
    except ValueError as exc:
        raise ValueError(f"Invalid k in metric spec {spec!r}: {k_str!r}") from exc
    if name not in _METRIC_CONSTRUCTORS:
        valid = ", ".join(sorted(_METRIC_CONSTRUCTORS))
        raise ValueError(
            f"Unknown metric {name!r} in spec {spec!r}. Known metrics: {valid}"
        )
    return _METRIC_CONSTRUCTORS[name](k=k)


def _parse_metrics(spec: str) -> list[Any]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("At least one metric is required (e.g. --metrics recall@5)")
    return [_parse_metric_spec(p) for p in parts]


def _load_pipeline(spec: str) -> Any:
    """Import and instantiate a pipeline class from a ``module:ClassName`` spec."""
    if ":" not in spec:
        raise ValueError(
            f"Invalid --pipeline spec {spec!r}: expected ``module:ClassName``"
        )
    module_path, _, attr = spec.partition(":")
    module_path = module_path.strip()
    attr = attr.strip()
    if not module_path or not attr:
        raise ValueError(
            f"Invalid --pipeline spec {spec!r}: both module and attribute are required"
        )
    try:
        module = importlib.import_module(module_path)
    except ImportError as exc:
        raise ValueError(
            f"Could not import pipeline module {module_path!r}: {exc}"
        ) from exc
    if not hasattr(module, attr):
        raise ValueError(
            f"Module {module_path!r} has no attribute {attr!r}"
        )
    factory = getattr(module, attr)
    return factory()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rageval",
        description="Component-aware evaluation for RAG systems.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"rageval {__import__('rageval').__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser(
        "eval",
        help="Run an evaluation and write a report.",
        description=(
            "Run the configured pipeline against the dataset and write an "
            "HTML report (plus a JSON report next to it)."
        ),
    )
    eval_parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="Path to a custom JSON dataset (see load_custom docs).",
    )
    eval_parser.add_argument(
        "--pipeline",
        required=True,
        help="Pipeline factory as ``module:ClassName`` — imported at runtime.",
    )
    eval_parser.add_argument(
        "--metrics",
        default="recall@5,mrr@10",
        help="Comma-separated metric specs (e.g. recall@5,precision@5,mrr@10,ndcg@10,map@10).",
    )
    eval_parser.add_argument(
        "--output",
        type=Path,
        default=Path("report.html"),
        help="Output HTML path. A sibling .json is written alongside.",
    )
    eval_parser.add_argument(
        "--dataset-name",
        default=None,
        help="Optional label for the report metadata. Defaults to the dataset filename stem.",
    )

    compare_parser = subparsers.add_parser(
        "compare",
        help="Diff two JSON reports and write an HTML side-by-side view.",
        description=(
            "Load two JSON reports produced by ``rageval eval`` (or a Python "
            "script using JSONReporter) and produce an HTML diff showing "
            "aggregate deltas and per-query movers."
        ),
    )
    compare_parser.add_argument(
        "baseline",
        type=Path,
        help="Path to the baseline JSON report.",
    )
    compare_parser.add_argument(
        "candidate",
        type=Path,
        help="Path to the candidate JSON report.",
    )
    compare_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("compare.html"),
        help="Output HTML path. Default: compare.html",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "eval":
        return _run_eval(args)
    if args.command == "compare":
        return _run_compare(args)
    # argparse with required=True on the subparser makes this unreachable.
    parser.error(f"Unknown command: {args.command}")  # pragma: no cover
    return 2  # pragma: no cover


def _run_eval(args: argparse.Namespace) -> int:
    try:
        metrics = _parse_metrics(args.metrics)
        pipeline = _load_pipeline(args.pipeline)
        dataset = load_custom(args.dataset)
    except (ValueError, FileNotFoundError) as exc:
        print(f"rageval: error: {exc}", file=sys.stderr)
        return 2

    dataset_name = args.dataset_name or Path(args.dataset).stem
    report = Evaluator().run(
        pipeline=pipeline,
        dataset=dataset,
        metrics=metrics,
        dataset_name=dataset_name,
    )

    html_path = Path(args.output)
    json_path = html_path.with_suffix(".json")
    HTMLReporter().write(report, html_path)
    JSONReporter().write(report, json_path)

    print(f"Wrote {html_path}")
    print(f"Wrote {json_path}")
    print()
    print("Aggregate metrics:")
    for m in report.metrics:
        print(f"  {m.name:<14} {m.aggregate:.3f}")
    if report.metadata.retrieve_latency is not None:
        r = report.metadata.retrieve_latency
        print(
            f"\nretrieve latency  mean {r.mean_ms:.1f}ms  "
            f"p50 {r.p50_ms:.1f}ms  p95 {r.p95_ms:.1f}ms  "
            f"(n={r.count})"
        )
    if report.metadata.generate_latency is not None:
        g = report.metadata.generate_latency
        print(
            f"generate latency  mean {g.mean_ms:.1f}ms  "
            f"p50 {g.p50_ms:.1f}ms  p95 {g.p95_ms:.1f}ms  "
            f"(n={g.count})"
        )
    return 0


def _run_compare(args: argparse.Namespace) -> int:
    try:
        baseline = load_json_report(args.baseline)
        candidate = load_json_report(args.candidate)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"rageval: error: {exc}", file=sys.stderr)
        return 2

    diff = Comparator().diff(baseline, candidate)
    out_path = Path(args.output)
    HTMLCompareReporter().write(diff, out_path)

    print(f"Wrote {out_path}")
    print()
    print("Aggregate deltas (candidate - baseline):")
    for delta in diff.metric_deltas:
        print(
            f"  {delta.name:<14} "
            f"{delta.baseline_aggregate:.3f} -> "
            f"{delta.candidate_aggregate:.3f} "
            f"({delta.aggregate_delta:+.3f})"
        )
    if diff.only_in_baseline:
        print(f"\nmetrics only in baseline: {', '.join(diff.only_in_baseline)}")
    if diff.only_in_candidate:
        print(f"\nmetrics only in candidate: {', '.join(diff.only_in_candidate)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
