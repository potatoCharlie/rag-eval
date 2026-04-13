"""Tests for retrieval metrics: RecallAtK, PrecisionAtK, MRR, NDCGAtK, MAPAtK."""

from __future__ import annotations

import math

import pytest

from rageval.core.types import Document, EvalResult, EvalSample, ErrorStage
from rageval.metrics.retrieval import MAPAtK, MRR, NDCGAtK, PrecisionAtK, RecallAtK


def _result(
    query_id: str,
    retrieved_ids: list[str],
    relevant_ids: set[str],
    *,
    error_stage: ErrorStage | None = None,
    error: str | None = None,
) -> EvalResult:
    sample = EvalSample(
        query_id=query_id,
        query=f"q for {query_id}",
        relevant_doc_ids=frozenset(relevant_ids),
    )
    return EvalResult(
        sample=sample,
        retrieved_docs=[Document(id=i, content="x") for i in retrieved_ids],
        error=error,
        error_stage=error_stage,
    )


# ----------------------------------------------------------------------
# Constructor validation
# ----------------------------------------------------------------------
@pytest.mark.parametrize("metric_cls", [RecallAtK, PrecisionAtK, MRR, NDCGAtK, MAPAtK])
@pytest.mark.parametrize("bad_k", [0, -1, -10])
def test_metric_rejects_non_positive_k(metric_cls, bad_k):
    with pytest.raises(ValueError):
        metric_cls(k=bad_k)


@pytest.mark.parametrize(
    "metric_cls,name",
    [
        (RecallAtK, "recall@5"),
        (PrecisionAtK, "precision@5"),
        (MRR, "mrr@5"),
        (NDCGAtK, "ndcg@5"),
        (MAPAtK, "map@5"),
    ],
)
def test_metric_name_encodes_k(metric_cls, name):
    assert metric_cls(k=5).name == name


# ----------------------------------------------------------------------
# RecallAtK
# ----------------------------------------------------------------------
class TestRecallAtK:
    def test_all_relevant_retrieved(self):
        results = [_result("q1", ["d1", "d2"], {"d1", "d2"})]
        out = RecallAtK(k=5).compute(results)
        assert out.aggregate == 1.0
        assert out.per_query[0].score == 1.0

    def test_no_relevant_in_ground_truth_scored_zero(self):
        results = [_result("q1", ["d1"], set())]
        out = RecallAtK(k=5).compute(results)
        assert out.per_query[0].score == 0.0
        assert out.aggregate == 0.0

    def test_empty_retrieval(self):
        results = [_result("q1", [], {"d1"})]
        out = RecallAtK(k=5).compute(results)
        assert out.per_query[0].score == 0.0

    def test_partial_recall(self):
        results = [_result("q1", ["d1", "d9"], {"d1", "d2"})]
        out = RecallAtK(k=5).compute(results)
        assert out.per_query[0].score == 0.5

    def test_truncation_at_metric_k(self):
        # evaluator fetched 5 docs, RecallAtK(k=2) only looks at first 2.
        results = [_result("q1", ["d9", "d8", "d1", "d2", "d3"], {"d1", "d2"})]
        out = RecallAtK(k=2).compute(results)
        assert out.per_query[0].score == 0.0  # d1/d2 not in first 2

    def test_excludes_retrieve_error_stage(self):
        results = [
            _result("q1", ["d1"], {"d1"}),
            _result("q2", [], {"d2"}, error_stage=ErrorStage.RETRIEVE, error="boom"),
        ]
        out = RecallAtK(k=5).compute(results)
        assert [p.query_id for p in out.per_query] == ["q1"]
        assert out.aggregate == 1.0

    def test_includes_generate_error_stage(self):
        results = [
            _result("q1", ["d1"], {"d1"}, error_stage=ErrorStage.GENERATE, error="boom"),
        ]
        out = RecallAtK(k=5).compute(results)
        assert [p.query_id for p in out.per_query] == ["q1"]
        assert out.per_query[0].score == 1.0

    def test_empty_results_aggregate_zero(self):
        out = RecallAtK(k=5).compute([])
        assert out.aggregate == 0.0
        assert out.per_query == []


# ----------------------------------------------------------------------
# PrecisionAtK
# ----------------------------------------------------------------------
class TestPrecisionAtK:
    def test_all_relevant(self):
        results = [_result("q1", ["d1", "d2"], {"d1", "d2"})]
        out = PrecisionAtK(k=2).compute(results)
        assert out.per_query[0].score == 1.0

    def test_partial(self):
        results = [_result("q1", ["d1", "d9", "d8", "d7"], {"d1"})]
        out = PrecisionAtK(k=4).compute(results)
        assert out.per_query[0].score == 0.25

    def test_no_relevant_returns_zero(self):
        results = [_result("q1", ["d1", "d2"], set())]
        out = PrecisionAtK(k=2).compute(results)
        assert out.per_query[0].score == 0.0

    def test_empty_retrieval(self):
        results = [_result("q1", [], {"d1"})]
        out = PrecisionAtK(k=5).compute(results)
        assert out.per_query[0].score == 0.0

    def test_truncation(self):
        results = [_result("q1", ["d1", "d2", "d3", "d4"], {"d3", "d4"})]
        out = PrecisionAtK(k=2).compute(results)
        # only d1, d2 considered — neither is relevant
        assert out.per_query[0].score == 0.0

    def test_excludes_retrieve_error(self):
        results = [
            _result("q1", ["d1"], {"d1"}),
            _result("q2", [], {"d2"}, error_stage=ErrorStage.RETRIEVE, error="x"),
        ]
        out = PrecisionAtK(k=1).compute(results)
        assert [p.query_id for p in out.per_query] == ["q1"]


# ----------------------------------------------------------------------
# MRR
# ----------------------------------------------------------------------
class TestMRR:
    def test_first_position(self):
        results = [_result("q1", ["d1", "d2"], {"d1"})]
        out = MRR(k=5).compute(results)
        assert out.per_query[0].score == 1.0

    def test_third_position(self):
        results = [_result("q1", ["d9", "d8", "d1"], {"d1"})]
        out = MRR(k=5).compute(results)
        assert out.per_query[0].score == pytest.approx(1.0 / 3.0)

    def test_none_found(self):
        results = [_result("q1", ["d9", "d8"], {"d1"})]
        out = MRR(k=5).compute(results)
        assert out.per_query[0].score == 0.0

    def test_truncation_drops_relevant_after_k(self):
        # relevant doc is at position 5, but k=3 — should not score it
        results = [_result("q1", ["d9", "d8", "d7", "d6", "d1"], {"d1"})]
        out = MRR(k=3).compute(results)
        assert out.per_query[0].score == 0.0

    def test_empty_retrieval(self):
        results = [_result("q1", [], {"d1"})]
        out = MRR(k=5).compute(results)
        assert out.per_query[0].score == 0.0

    def test_no_relevant_returns_zero(self):
        results = [_result("q1", ["d1"], set())]
        out = MRR(k=5).compute(results)
        assert out.per_query[0].score == 0.0

    def test_excludes_retrieve_error_includes_generate_error(self):
        results = [
            _result("q1", ["d1"], {"d1"}),
            _result("q2", [], {"d2"}, error_stage=ErrorStage.RETRIEVE, error="x"),
            _result("q3", ["d3"], {"d3"}, error_stage=ErrorStage.GENERATE, error="y"),
        ]
        out = MRR(k=5).compute(results)
        assert [p.query_id for p in out.per_query] == ["q1", "q3"]
        assert out.aggregate == 1.0


# ----------------------------------------------------------------------
# Cross-cutting
# ----------------------------------------------------------------------
def test_per_query_joinable_by_query_id():
    results = [
        _result("qA", ["d1"], {"d1"}),
        _result("qB", ["d2"], {"d3"}),
    ]
    out = RecallAtK(k=5).compute(results)
    by_qid = {p.query_id: p.score for p in out.per_query}
    assert by_qid == {"qA": 1.0, "qB": 0.0}


def test_aggregate_is_mean_of_per_query():
    results = [
        _result("q1", ["d1"], {"d1"}),       # 1.0
        _result("q2", ["d9"], {"d2"}),       # 0.0
        _result("q3", ["d3"], {"d3", "d4"}), # 0.5
    ]
    out = RecallAtK(k=5).compute(results)
    assert out.aggregate == pytest.approx((1.0 + 0.0 + 0.5) / 3.0)


def test_mixed_fixture(mixed_results):
    """Use the shared mixed-status fixture to validate filtering end to end."""
    out = RecallAtK(k=5).compute(mixed_results)
    qids = [p.query_id for p in out.per_query]
    # q2 (RETRIEVE error) excluded; q1, q3 (generate err), q4 included
    assert qids == ["q1", "q3", "q4"]


# ----------------------------------------------------------------------
# Regression: duplicate retrieved docs must not inflate scores
# ----------------------------------------------------------------------
class TestDuplicateRetrievedDocsAreDeduped:
    """Spec §3.5 uses |retrieved[:k] ∩ relevant| — set intersection semantics.

    A misbehaving pipeline that returns the same relevant doc multiple times
    must not cause Recall to exceed 1.0 or Precision to double-count hits.
    """

    def test_recall_does_not_exceed_one_with_duplicates(self):
        # d1 is relevant and is returned twice; only one unique hit.
        results = [_result("q1", ["d1", "d1", "d2"], {"d1"})]
        out = RecallAtK(k=5).compute(results)
        assert out.per_query[0].score == 1.0  # not 2.0

    def test_precision_does_not_double_count_duplicates(self):
        # d1 relevant, returned twice. k=4 → precision = 1 unique hit / 4 = 0.25.
        results = [_result("q1", ["d1", "d1", "d2", "d3"], {"d1"})]
        out = PrecisionAtK(k=4).compute(results)
        assert out.per_query[0].score == pytest.approx(0.25)

    def test_mrr_unchanged_by_duplicates(self):
        # MRR only cares about first rank — duplicates are irrelevant.
        results = [_result("q1", ["d9", "d1", "d1"], {"d1"})]
        out = MRR(k=5).compute(results)
        assert out.per_query[0].score == pytest.approx(0.5)


# ----------------------------------------------------------------------
# NDCGAtK
# ----------------------------------------------------------------------
class TestNDCGAtK:
    def test_perfect_ranking_is_one(self):
        results = [_result("q1", ["d1", "d2", "d3"], {"d1", "d2"})]
        out = NDCGAtK(k=3).compute(results)
        assert out.per_query[0].score == pytest.approx(1.0)

    def test_worse_ranking_between_zero_and_one(self):
        # d1 is relevant but returned at rank 2. d2 is also relevant but not
        # returned. DCG = 1 / log2(3). IDCG has 2 hits at ranks 1,2.
        results = [_result("q1", ["d_irrelevant", "d1", "d_other"], {"d1", "d2"})]
        out = NDCGAtK(k=3).compute(results)
        expected_dcg = 1.0 / math.log2(3)
        expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
        assert out.per_query[0].score == pytest.approx(expected_dcg / expected_idcg)
        assert 0.0 < out.per_query[0].score < 1.0

    def test_no_hits_is_zero(self):
        results = [_result("q1", ["d_a", "d_b"], {"d_rel"})]
        out = NDCGAtK(k=3).compute(results)
        assert out.per_query[0].score == 0.0

    def test_no_relevant_docs_is_zero(self):
        results = [_result("q1", ["d1"], set())]
        out = NDCGAtK(k=3).compute(results)
        assert out.per_query[0].score == 0.0

    def test_ranking_matters(self):
        # Same hit set, different order → different NDCG (earlier rank wins).
        better = [_result("q1", ["d1", "d_x", "d_y"], {"d1"})]
        worse = [_result("q2", ["d_x", "d_y", "d1"], {"d1"})]
        b = NDCGAtK(k=3).compute(better).per_query[0].score
        w = NDCGAtK(k=3).compute(worse).per_query[0].score
        assert b > w
        assert b == pytest.approx(1.0)

    def test_truncation_at_k(self):
        # d1 at rank 6 — with k=3, it's invisible.
        results = [
            _result(
                "q1",
                ["d_a", "d_b", "d_c", "d_d", "d_e", "d1"],
                {"d1"},
            )
        ]
        out = NDCGAtK(k=3).compute(results)
        assert out.per_query[0].score == 0.0

    def test_duplicates_deduped_by_first_occurrence(self):
        # d1 appears twice but should only be credited at its first rank.
        results = [_result("q1", ["d1", "d1", "d_other"], {"d1"})]
        out = NDCGAtK(k=3).compute(results)
        assert out.per_query[0].score == pytest.approx(1.0)

    def test_skips_retrieve_error(self):
        results = [
            _result("q1", [], {"d1"}, error="boom", error_stage=ErrorStage.RETRIEVE),
            _result("q2", ["d1"], {"d1"}),
        ]
        out = NDCGAtK(k=3).compute(results)
        assert [p.query_id for p in out.per_query] == ["q2"]
        assert out.per_query[0].score == 1.0

    def test_includes_generate_error(self):
        # Retrieval succeeded → retrieval metric must still score the row.
        results = [
            _result(
                "q1", ["d1"], {"d1"}, error="llm died", error_stage=ErrorStage.GENERATE
            )
        ]
        out = NDCGAtK(k=3).compute(results)
        assert out.per_query[0].score == 1.0

    def test_empty_results_returns_zero_aggregate(self):
        out = NDCGAtK(k=3).compute([])
        assert out.aggregate == 0.0
        assert out.per_query == []

    def test_idcg_caps_at_k(self):
        # 5 relevant docs but k=2, ideal can only get 2 hits.
        # Return 2 relevant in perfect order → score should be 1.0.
        results = [_result("q1", ["d1", "d2"], {"d1", "d2", "d3", "d4", "d5"})]
        out = NDCGAtK(k=2).compute(results)
        assert out.per_query[0].score == pytest.approx(1.0)


# ----------------------------------------------------------------------
# MAPAtK
# ----------------------------------------------------------------------
class TestMAPAtK:
    def test_perfect_ranking_is_one(self):
        # Both relevant docs at ranks 1 and 2 → AP = (1/1 + 2/2) / 2 = 1.0
        results = [_result("q1", ["d1", "d2", "d3"], {"d1", "d2"})]
        out = MAPAtK(k=3).compute(results)
        assert out.per_query[0].score == pytest.approx(1.0)

    def test_imperfect_ranking(self):
        # Relevant d1 at rank 2 → precision@2=1/2. AP = (1/2) / 1 = 0.5
        results = [_result("q1", ["d_x", "d1", "d_y"], {"d1"})]
        out = MAPAtK(k=3).compute(results)
        assert out.per_query[0].score == pytest.approx(0.5)

    def test_two_relevant_one_late(self):
        # d1 at rank 1 (prec=1/1), d2 at rank 3 (prec=2/3).
        # AP = (1/1 + 2/3) / 2 = 5/6
        results = [_result("q1", ["d1", "d_x", "d2"], {"d1", "d2"})]
        out = MAPAtK(k=3).compute(results)
        assert out.per_query[0].score == pytest.approx(5.0 / 6.0)

    def test_no_hits_is_zero(self):
        results = [_result("q1", ["d_a", "d_b"], {"d_rel"})]
        out = MAPAtK(k=3).compute(results)
        assert out.per_query[0].score == 0.0

    def test_no_relevant_docs_is_zero(self):
        results = [_result("q1", ["d1"], set())]
        out = MAPAtK(k=3).compute(results)
        assert out.per_query[0].score == 0.0

    def test_truncation_at_k(self):
        # d1 is at rank 4, k=3 → invisible
        results = [_result("q1", ["d_a", "d_b", "d_c", "d1"], {"d1"})]
        out = MAPAtK(k=3).compute(results)
        assert out.per_query[0].score == 0.0

    def test_denom_caps_at_k(self):
        # 5 relevant docs, k=2: perfect top-2 → AP = (1/1 + 2/2) / min(2,5) = 1.0
        results = [_result("q1", ["d1", "d2"], {"d1", "d2", "d3", "d4", "d5"})]
        out = MAPAtK(k=2).compute(results)
        assert out.per_query[0].score == pytest.approx(1.0)

    def test_duplicates_deduped_by_first_occurrence(self):
        # d1 at rank 1, duplicate at rank 2 (ignored). Only one hit → AP = 1/1 / 1 = 1.0
        results = [_result("q1", ["d1", "d1", "d_x"], {"d1"})]
        out = MAPAtK(k=3).compute(results)
        assert out.per_query[0].score == pytest.approx(1.0)

    def test_skips_retrieve_error(self):
        results = [
            _result("q1", [], {"d1"}, error="boom", error_stage=ErrorStage.RETRIEVE),
            _result("q2", ["d1"], {"d1"}),
        ]
        out = MAPAtK(k=3).compute(results)
        assert [p.query_id for p in out.per_query] == ["q2"]

    def test_includes_generate_error(self):
        results = [
            _result("q1", ["d1"], {"d1"}, error="gen fail", error_stage=ErrorStage.GENERATE),
        ]
        out = MAPAtK(k=3).compute(results)
        assert out.per_query[0].score == 1.0

    def test_empty_results_returns_zero_aggregate(self):
        out = MAPAtK(k=3).compute([])
        assert out.aggregate == 0.0

    def test_aggregate_is_mean_of_per_query(self):
        # q1: AP=1.0 (perfect), q2: AP=0.5 (d1 at rank 2). Mean = 0.75
        results = [
            _result("q1", ["d1"], {"d1"}),
            _result("q2", ["d_x", "d1"], {"d1"}),
        ]
        out = MAPAtK(k=3).compute(results)
        assert out.aggregate == pytest.approx(0.75)
