"""Tests for dataset loaders (custom JSON + BEIR via ir_datasets)."""

from __future__ import annotations

import builtins
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from rageval.datasets.loader import (
    _ir_dataset_to_samples,
    load_beir,
    load_custom,
)


# ----------------------------------------------------------------------
# load_custom
# ----------------------------------------------------------------------
class TestLoadCustom:
    def _write(self, tmp_path: Path, data: Any) -> Path:
        p = tmp_path / "ds.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        return p

    def test_full_row(self, tmp_path):
        path = self._write(
            tmp_path,
            [
                {
                    "query_id": "q1",
                    "query": "what?",
                    "expected_answer": "this",
                    "relevant_doc_ids": ["d1", "d2"],
                }
            ],
        )
        out = load_custom(path)
        assert len(out) == 1
        s = out[0]
        assert s.query_id == "q1"
        assert s.query == "what?"
        assert s.expected_answer == "this"
        assert s.relevant_doc_ids == frozenset({"d1", "d2"})

    def test_missing_query_id_falls_back_to_index(self, tmp_path):
        path = self._write(
            tmp_path,
            [
                {"query": "a", "relevant_doc_ids": ["d1"]},
                {"query": "b", "relevant_doc_ids": ["d2"]},
            ],
        )
        out = load_custom(path)
        assert out[0].query_id == "0"
        assert out[1].query_id == "1"

    def test_missing_expected_answer_ok(self, tmp_path):
        path = self._write(
            tmp_path,
            [{"query_id": "q1", "query": "x", "relevant_doc_ids": ["d1"]}],
        )
        out = load_custom(path)
        assert out[0].expected_answer is None

    def test_missing_relevant_doc_ids_defaults_to_empty(self, tmp_path):
        path = self._write(
            tmp_path,
            [{"query_id": "q1", "query": "x", "expected_answer": "y"}],
        )
        out = load_custom(path)
        assert out[0].relevant_doc_ids == frozenset()

    def test_non_list_input_raises(self, tmp_path):
        path = self._write(tmp_path, {"not": "a list"})
        with pytest.raises(ValueError, match="JSON array"):
            load_custom(path)

    def test_non_object_row_raises(self, tmp_path):
        path = self._write(tmp_path, ["not an object"])
        with pytest.raises(ValueError, match="must be an object"):
            load_custom(path)

    def test_missing_query_raises(self, tmp_path):
        path = self._write(tmp_path, [{"query_id": "q1"}])
        with pytest.raises(ValueError, match="missing string 'query'"):
            load_custom(path)

    def test_non_string_expected_answer_raises(self, tmp_path):
        path = self._write(
            tmp_path,
            [{"query": "q", "expected_answer": 42}],
        )
        with pytest.raises(ValueError, match="non-string expected_answer"):
            load_custom(path)

    def test_non_list_relevant_doc_ids_raises(self, tmp_path):
        path = self._write(
            tmp_path,
            [{"query": "q", "relevant_doc_ids": "d1"}],
        )
        with pytest.raises(ValueError, match="must be a list"):
            load_custom(path)

    def test_file_not_found_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_custom(tmp_path / "missing.json")

    def test_warns_on_empty_ground_truth(self, tmp_path, caplog):
        path = self._write(
            tmp_path,
            [
                {"query_id": "q1", "query": "x"},  # no expected_answer, no rel docs
                {"query_id": "q2", "query": "y", "relevant_doc_ids": ["d1"]},
            ],
        )
        with caplog.at_level(logging.WARNING):
            out = load_custom(path)
        assert len(out) == 2
        assert any("neither expected_answer nor relevant_doc_ids" in r.message for r in caplog.records)

    def test_query_id_coerced_to_string(self, tmp_path):
        path = self._write(
            tmp_path,
            [{"query_id": 42, "query": "x", "relevant_doc_ids": ["d1"]}],
        )
        out = load_custom(path)
        assert out[0].query_id == "42"

    def test_duplicate_query_id_raises(self, tmp_path):
        # Regression: two rows with the same query_id would silently share a
        # join key and corrupt per-query reporting. Fail fast instead.
        path = self._write(
            tmp_path,
            [
                {"query_id": "q1", "query": "first", "relevant_doc_ids": ["d1"]},
                {"query_id": "q1", "query": "second", "relevant_doc_ids": ["d2"]},
            ],
        )
        with pytest.raises(ValueError, match="duplicate query_id"):
            load_custom(path)

    def test_duplicate_query_id_across_coercion_raises(self, tmp_path):
        # query_id=1 (int) and query_id="1" (str) collide after coercion.
        path = self._write(
            tmp_path,
            [
                {"query_id": 1, "query": "int", "relevant_doc_ids": ["d1"]},
                {"query_id": "1", "query": "str", "relevant_doc_ids": ["d2"]},
            ],
        )
        with pytest.raises(ValueError, match="duplicate query_id"):
            load_custom(path)

    def test_null_relevant_doc_ids_treated_as_empty(self, tmp_path):
        # Regression: replaced `row.get("relevant_doc_ids") or []` with a
        # stricter default pattern. An explicit null must still be allowed.
        path = self._write(
            tmp_path,
            [{"query": "x", "expected_answer": "ans", "relevant_doc_ids": None}],
        )
        out = load_custom(path)
        assert out[0].relevant_doc_ids == frozenset()


# ----------------------------------------------------------------------
# load_beir — ImportError branch
# ----------------------------------------------------------------------
def test_load_beir_raises_when_ir_datasets_missing(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "ir_datasets":
            raise ImportError("nope")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="ir-datasets"):
        load_beir("scifact")


# ----------------------------------------------------------------------
# _ir_dataset_to_samples — fake dataset object
# ----------------------------------------------------------------------
@dataclass
class _FakeQuery:
    query_id: str
    text: str


@dataclass
class _FakeQrel:
    query_id: str
    doc_id: str
    relevance: int


@dataclass
class _FakeDataset:
    queries: list[_FakeQuery]
    qrels: list[_FakeQrel]
    has_qrels_value: bool = True

    def queries_iter(self):
        return iter(self.queries)

    def qrels_iter(self):
        return iter(self.qrels)

    def has_qrels(self):
        return self.has_qrels_value


class TestIrDatasetToSamples:
    def test_basic_conversion(self):
        ds = _FakeDataset(
            queries=[_FakeQuery("q1", "first?"), _FakeQuery("q2", "second?")],
            qrels=[
                _FakeQrel("q1", "d1", 1),
                _FakeQrel("q1", "d2", 2),
                _FakeQrel("q2", "d3", 1),
            ],
        )
        samples = _ir_dataset_to_samples(ds)
        assert len(samples) == 2
        s1 = next(s for s in samples if s.query_id == "q1")
        assert s1.query == "first?"
        assert s1.expected_answer is None
        assert s1.relevant_doc_ids == frozenset({"d1", "d2"})

    def test_zero_relevance_qrels_excluded(self):
        ds = _FakeDataset(
            queries=[_FakeQuery("q1", "x")],
            qrels=[_FakeQrel("q1", "d1", 0), _FakeQrel("q1", "d2", 1)],
        )
        samples = _ir_dataset_to_samples(ds)
        assert samples[0].relevant_doc_ids == frozenset({"d2"})

    def test_query_with_no_qrels_has_empty_relevant(self):
        ds = _FakeDataset(
            queries=[_FakeQuery("q1", "x")],
            qrels=[],
        )
        samples = _ir_dataset_to_samples(ds)
        assert samples[0].relevant_doc_ids == frozenset()

    def test_dataset_without_qrels(self):
        ds = _FakeDataset(
            queries=[_FakeQuery("q1", "x")],
            qrels=[],
            has_qrels_value=False,
        )
        samples = _ir_dataset_to_samples(ds)
        assert samples[0].relevant_doc_ids == frozenset()

    def test_query_id_coerced_to_string(self):
        ds = _FakeDataset(
            queries=[_FakeQuery(query_id=7, text="x")],  # type: ignore[arg-type]
            qrels=[],
        )
        samples = _ir_dataset_to_samples(ds)
        assert samples[0].query_id == "7"


# ----------------------------------------------------------------------
# load_beir — happy path with monkeypatched ir_datasets
# ----------------------------------------------------------------------
def test_load_beir_happy_path(monkeypatch):
    fake_ds = _FakeDataset(
        queries=[_FakeQuery("q1", "what")],
        qrels=[_FakeQrel("q1", "d1", 1)],
    )

    class _FakeIrDatasets:
        @staticmethod
        def load(name: str):
            assert name == "beir/scifact/test"
            return fake_ds

    import sys

    monkeypatch.setitem(sys.modules, "ir_datasets", _FakeIrDatasets())
    out = load_beir("scifact", split="test")
    assert len(out) == 1
    assert out[0].query_id == "q1"
    assert out[0].relevant_doc_ids == frozenset({"d1"})


def test_load_beir_falls_back_to_raw_id(monkeypatch):
    fake_ds = _FakeDataset(queries=[_FakeQuery("q1", "x")], qrels=[])

    class _FakeIrDatasets:
        @staticmethod
        def load(name: str):
            if name.startswith("beir/"):
                raise KeyError(name)
            return fake_ds

    import sys

    monkeypatch.setitem(sys.modules, "ir_datasets", _FakeIrDatasets())
    out = load_beir("custom-id")
    assert len(out) == 1


def test_load_beir_raises_on_total_failure(monkeypatch):
    class _FakeIrDatasets:
        @staticmethod
        def load(name: str):
            raise KeyError(name)

    import sys

    monkeypatch.setitem(sys.modules, "ir_datasets", _FakeIrDatasets())
    with pytest.raises(ValueError, match="Could not load BEIR dataset"):
        load_beir("nonexistent")
