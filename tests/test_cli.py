"""Tests for the rageval CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from rageval.cli import (
    _load_pipeline,
    _parse_metric_spec,
    _parse_metrics,
    main,
)
from rageval.core.types import Document
from rageval.metrics.retrieval import MAPAtK, MRR, NDCGAtK, PrecisionAtK, RecallAtK


# ----------------------------------------------------------------------
# Metric spec parsing
# ----------------------------------------------------------------------
class TestParseMetricSpec:
    def test_recall(self):
        m = _parse_metric_spec("recall@5")
        assert isinstance(m, RecallAtK)
        assert m.k == 5

    def test_precision(self):
        m = _parse_metric_spec("precision@3")
        assert isinstance(m, PrecisionAtK)
        assert m.k == 3

    def test_mrr(self):
        m = _parse_metric_spec("mrr@10")
        assert isinstance(m, MRR)
        assert m.k == 10

    def test_ndcg(self):
        m = _parse_metric_spec("ndcg@10")
        assert isinstance(m, NDCGAtK)
        assert m.k == 10

    def test_map(self):
        m = _parse_metric_spec("map@5")
        assert isinstance(m, MAPAtK)
        assert m.k == 5

    def test_case_insensitive_name(self):
        m = _parse_metric_spec("Recall@5")
        assert isinstance(m, RecallAtK)

    def test_missing_at_raises(self):
        with pytest.raises(ValueError, match="expected"):
            _parse_metric_spec("recall5")

    def test_unknown_metric_raises(self):
        with pytest.raises(ValueError, match="Unknown metric"):
            _parse_metric_spec("bleu@5")

    def test_non_int_k_raises(self):
        with pytest.raises(ValueError, match="Invalid k"):
            _parse_metric_spec("recall@five")


class TestParseMetrics:
    def test_multiple_metrics(self):
        out = _parse_metrics("recall@5, precision@5, mrr@10")
        assert len(out) == 3
        assert [m.name for m in out] == ["recall@5", "precision@5", "mrr@10"]

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="At least one"):
            _parse_metrics("")

    def test_bad_spec_propagates(self):
        with pytest.raises(ValueError, match="Unknown metric"):
            _parse_metrics("recall@5,foo@3")


# ----------------------------------------------------------------------
# Pipeline loader
# ----------------------------------------------------------------------
class _CliTestPipeline:
    """Module-level class referenced by _load_pipeline spec."""

    def retrieve(self, query: str, k: int = 5):
        return [Document(id="d1", content="alpha")]


class TestLoadPipeline:
    def test_load_from_module(self, monkeypatch):
        # Register a synthetic module at import time.
        import types

        mod = types.ModuleType("cli_fake_pipeline")
        mod.MyPipe = _CliTestPipeline  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "cli_fake_pipeline", mod)

        pipe = _load_pipeline("cli_fake_pipeline:MyPipe")
        assert isinstance(pipe, _CliTestPipeline)

    def test_bad_spec_no_colon(self):
        with pytest.raises(ValueError, match="module:ClassName"):
            _load_pipeline("justamodule")

    def test_empty_parts_raises(self):
        with pytest.raises(ValueError, match="both module and attribute"):
            _load_pipeline("mod:")

    def test_import_error_wrapped(self):
        with pytest.raises(ValueError, match="Could not import"):
            _load_pipeline("nonexistent_module_xyz:Foo")

    def test_missing_attribute_raises(self, monkeypatch):
        import types

        mod = types.ModuleType("cli_fake_empty")
        monkeypatch.setitem(sys.modules, "cli_fake_empty", mod)
        with pytest.raises(ValueError, match="no attribute"):
            _load_pipeline("cli_fake_empty:Missing")


# ----------------------------------------------------------------------
# Full eval command
# ----------------------------------------------------------------------
def _write_dataset(path: Path) -> None:
    data = [
        {
            "query_id": "q1",
            "query": "what is alpha?",
            "expected_answer": "alpha",
            "relevant_doc_ids": ["d1"],
        },
        {
            "query_id": "q2",
            "query": "what is beta?",
            "expected_answer": "beta",
            "relevant_doc_ids": ["d2"],
        },
    ]
    path.write_text(json.dumps(data), encoding="utf-8")


class _CliE2EPipeline:
    def retrieve(self, query: str, k: int = 5):
        if "alpha" in query:
            return [Document(id="d1", content="alpha")]
        return [Document(id="d2", content="beta")]


class TestMainEval:
    def test_happy_path_writes_html_and_json(self, tmp_path, monkeypatch, capsys):
        import types

        mod = types.ModuleType("cli_e2e_fake")
        mod.Pipe = _CliE2EPipeline  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "cli_e2e_fake", mod)

        ds_path = tmp_path / "ds.json"
        _write_dataset(ds_path)
        out_path = tmp_path / "report.html"

        rc = main(
            [
                "eval",
                "--dataset",
                str(ds_path),
                "--pipeline",
                "cli_e2e_fake:Pipe",
                "--metrics",
                "recall@5,mrr@5",
                "--output",
                str(out_path),
            ]
        )
        assert rc == 0
        assert out_path.exists()
        json_out = out_path.with_suffix(".json")
        assert json_out.exists()

        captured = capsys.readouterr()
        assert "recall@5" in captured.out
        assert "mrr@5" in captured.out

        # Verify the JSON report is parseable and has the shape we expect.
        data = json.loads(json_out.read_text())
        assert "aggregate" in data
        assert "recall@5" in data["aggregate"]

    def test_bad_metric_spec_exit_2(self, tmp_path, monkeypatch, capsys):
        import types

        mod = types.ModuleType("cli_bad_m")
        mod.Pipe = _CliE2EPipeline  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "cli_bad_m", mod)
        ds_path = tmp_path / "ds.json"
        _write_dataset(ds_path)

        rc = main(
            [
                "eval",
                "--dataset",
                str(ds_path),
                "--pipeline",
                "cli_bad_m:Pipe",
                "--metrics",
                "bleu@5",
                "--output",
                str(tmp_path / "out.html"),
            ]
        )
        assert rc == 2
        err = capsys.readouterr().err
        assert "Unknown metric" in err

    def test_missing_dataset_exit_2(self, tmp_path, monkeypatch, capsys):
        import types

        mod = types.ModuleType("cli_missing")
        mod.Pipe = _CliE2EPipeline  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "cli_missing", mod)

        rc = main(
            [
                "eval",
                "--dataset",
                str(tmp_path / "nope.json"),
                "--pipeline",
                "cli_missing:Pipe",
                "--metrics",
                "recall@5",
                "--output",
                str(tmp_path / "out.html"),
            ]
        )
        assert rc == 2

    def test_dataset_name_defaults_to_stem(self, tmp_path, monkeypatch):
        import types

        mod = types.ModuleType("cli_stem")
        mod.Pipe = _CliE2EPipeline  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "cli_stem", mod)

        ds_path = tmp_path / "myds.json"
        _write_dataset(ds_path)
        out_path = tmp_path / "out.html"
        rc = main(
            [
                "eval",
                "--dataset",
                str(ds_path),
                "--pipeline",
                "cli_stem:Pipe",
                "--metrics",
                "recall@5",
                "--output",
                str(out_path),
            ]
        )
        assert rc == 0
        data = json.loads(out_path.with_suffix(".json").read_text())
        assert data["metadata"]["dataset_name"] == "myds"

    def test_compare_happy_path(self, tmp_path, monkeypatch, capsys):
        import types

        mod = types.ModuleType("cli_compare_fake")
        mod.Pipe = _CliE2EPipeline  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "cli_compare_fake", mod)

        ds_path = tmp_path / "ds.json"
        _write_dataset(ds_path)

        # Produce two JSON reports (pointing at the same pipeline — self-diff,
        # all deltas will be flat, which is the simplest assertion).
        for out_name in ("base.html", "cand.html"):
            assert (
                main(
                    [
                        "eval",
                        "--dataset",
                        str(ds_path),
                        "--pipeline",
                        "cli_compare_fake:Pipe",
                        "--metrics",
                        "recall@5,mrr@5",
                        "--output",
                        str(tmp_path / out_name),
                    ]
                )
                == 0
            )

        diff_path = tmp_path / "diff.html"
        rc = main(
            [
                "compare",
                str(tmp_path / "base.json"),
                str(tmp_path / "cand.json"),
                "-o",
                str(diff_path),
            ]
        )
        assert rc == 0
        assert diff_path.exists()
        assert diff_path.read_text(encoding="utf-8").startswith("<!doctype html>")

        out = capsys.readouterr().out
        assert "Aggregate deltas" in out
        assert "recall@5" in out
        assert "+0.000" in out

    def test_compare_missing_file_exit_2(self, tmp_path, capsys):
        rc = main(
            [
                "compare",
                str(tmp_path / "nope1.json"),
                str(tmp_path / "nope2.json"),
                "-o",
                str(tmp_path / "diff.html"),
            ]
        )
        assert rc == 2
        err = capsys.readouterr().err
        assert "error:" in err

    def test_compare_surfaces_only_in_baseline(self, tmp_path, capsys):
        # Hand-roll two JSON reports with different metric sets so we exercise
        # the "only in baseline" / "only in candidate" print paths.
        import json as _json

        base = {
            "metadata": {
                "timestamp": "2026-04-11T00:00:00Z",
                "dataset_name": "base",
                "num_samples": 1,
                "num_failed": 0,
                "retrieval_k": 5,
            },
            "aggregate": {"recall@5": 1.0, "dropped@5": 0.5},
            "per_query": [
                {
                    "query_id": "q1",
                    "query": "x",
                    "status": "success",
                    "metrics": {"recall@5": 1.0, "dropped@5": 0.5},
                    "retrieved_doc_ids": ["d1"],
                }
            ],
        }
        cand = {
            "metadata": {
                "timestamp": "2026-04-11T01:00:00Z",
                "dataset_name": "cand",
                "num_samples": 1,
                "num_failed": 0,
                "retrieval_k": 5,
            },
            "aggregate": {"recall@5": 1.0, "added@5": 0.9},
            "per_query": [
                {
                    "query_id": "q1",
                    "query": "x",
                    "status": "success",
                    "metrics": {"recall@5": 1.0, "added@5": 0.9},
                    "retrieved_doc_ids": ["d1"],
                }
            ],
        }
        base_path = tmp_path / "base.json"
        cand_path = tmp_path / "cand.json"
        base_path.write_text(_json.dumps(base))
        cand_path.write_text(_json.dumps(cand))

        rc = main(
            [
                "compare",
                str(base_path),
                str(cand_path),
                "-o",
                str(tmp_path / "diff.html"),
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "only in baseline" in out
        assert "dropped@5" in out
        assert "only in candidate" in out
        assert "added@5" in out

    def test_prints_generate_latency_for_rag_pipeline(self, tmp_path, monkeypatch, capsys):
        import types

        class _RAGPipe:
            def retrieve(self, query, k=5):
                return [Document(id="d1", content="x")]

            def generate(self, query, docs):
                return "answer"

        mod = types.ModuleType("cli_rag_latency")
        mod.Pipe = _RAGPipe  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "cli_rag_latency", mod)

        ds_path = tmp_path / "ds.json"
        _write_dataset(ds_path)
        rc = main(
            [
                "eval",
                "--dataset",
                str(ds_path),
                "--pipeline",
                "cli_rag_latency:Pipe",
                "--metrics",
                "recall@5",
                "--output",
                str(tmp_path / "r.html"),
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "generate latency" in out

    def test_prints_latency_stats(self, tmp_path, monkeypatch, capsys):
        import types

        mod = types.ModuleType("cli_latency")
        mod.Pipe = _CliE2EPipeline  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "cli_latency", mod)

        ds_path = tmp_path / "ds.json"
        _write_dataset(ds_path)
        rc = main(
            [
                "eval",
                "--dataset",
                str(ds_path),
                "--pipeline",
                "cli_latency:Pipe",
                "--metrics",
                "recall@5",
                "--output",
                str(tmp_path / "r.html"),
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "retrieve latency" in out
        assert "p95" in out

    def test_custom_dataset_name(self, tmp_path, monkeypatch):
        import types

        mod = types.ModuleType("cli_custom_name")
        mod.Pipe = _CliE2EPipeline  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "cli_custom_name", mod)

        ds_path = tmp_path / "myds.json"
        _write_dataset(ds_path)
        out_path = tmp_path / "out.html"
        rc = main(
            [
                "eval",
                "--dataset",
                str(ds_path),
                "--pipeline",
                "cli_custom_name:Pipe",
                "--metrics",
                "recall@5",
                "--output",
                str(out_path),
                "--dataset-name",
                "my-custom-name",
            ]
        )
        assert rc == 0
        data = json.loads(out_path.with_suffix(".json").read_text())
        assert data["metadata"]["dataset_name"] == "my-custom-name"
