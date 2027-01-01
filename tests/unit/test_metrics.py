"""Metrics checked against values computed by hand."""

from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ragforge.evaluation import metrics as m

RANKED = ["d3", "d1", "d9", "d2", "d7"]
QRELS = {"d1": 1.0, "d2": 2.0, "d5": 1.0, "d8": 0.0}  # d8 is judged non-relevant


def test_recall_precision_hit_and_mrr() -> None:
    # Relevant: d1, d2, d5 (3 documents). d1 is at rank 2, d2 at rank 4.
    assert m.recall_at_k(RANKED, QRELS, 1) == 0.0
    assert m.recall_at_k(RANKED, QRELS, 2) == pytest.approx(1 / 3)
    assert m.recall_at_k(RANKED, QRELS, 5) == pytest.approx(2 / 3)
    assert m.precision_at_k(RANKED, QRELS, 2) == 0.5
    assert m.precision_at_k(RANKED, QRELS, 5) == pytest.approx(2 / 5)
    assert m.precision_at_k(RANKED[:2], QRELS, 5) == pytest.approx(
        1 / 5
    )  # short lists are penalized
    assert m.hit_at_k(RANKED, QRELS, 1) == 0.0
    assert m.hit_at_k(RANKED, QRELS, 2) == 1.0
    assert m.mrr_at_k(RANKED, QRELS, 5) == 0.5
    assert m.mrr_at_k(RANKED, QRELS, 1) == 0.0


def test_ndcg_uses_graded_linear_gain() -> None:
    # DCG@5 = 1/log2(3) + 2/log2(5); ideal order is grades 2, 1, 1.
    dcg = 1 / math.log2(3) + 2 / math.log2(5)
    idcg = 2 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert m.ndcg_at_k(RANKED, QRELS, 5) == pytest.approx(dcg / idcg)
    assert m.ndcg_at_k(["d2", "d1", "d5"], QRELS, 3) == pytest.approx(1.0)
    assert m.ndcg_at_k(["d1", "d2", "d5"], QRELS, 3) < 1.0  # grade 2 should come first
    # At k=1 the ideal is the single best document.
    assert m.ndcg_at_k(["d1"], QRELS, 1) == pytest.approx(0.5)


def test_average_precision() -> None:
    # Relevant at ranks 2 and 4: (1/2 + 2/4) / min(5, 3) = 1/3.
    assert m.average_precision_at_k(RANKED, QRELS, 5) == pytest.approx(1 / 3)
    # With k=2 the denominator is min(2, 3) = 2: (1/2) / 2.
    assert m.average_precision_at_k(RANKED, QRELS, 2) == pytest.approx(0.25)


@pytest.mark.parametrize("name", sorted(m.RETRIEVAL_METRICS))
def test_edge_cases_for_every_retrieval_metric(name: str) -> None:
    metric = m.RETRIEVAL_METRICS[name]
    assert metric([], QRELS, 5) == 0.0  # nothing retrieved
    assert metric(RANKED, {}, 5) == 0.0  # no judgements
    assert metric(RANKED, {"d3": 0.0, "d1": -1.0}, 5) == 0.0  # only non-relevant grades
    assert metric(["x", "y"], QRELS, 5) == 0.0  # only unjudged documents
    with pytest.raises(ValueError, match="k must be positive"):
        metric(RANKED, QRELS, 0)


docs = st.lists(st.sampled_from([f"d{i}" for i in range(12)]), unique=True, max_size=12)
grades = st.dictionaries(
    st.sampled_from([f"d{i}" for i in range(12)]), st.integers(0, 3), max_size=8
)


@given(ranked=docs, qrels=grades, k=st.integers(1, 15))
def test_retrieval_metrics_stay_in_range_and_recall_is_monotone(
    ranked: list[str], qrels: dict[str, int], k: int
) -> None:
    for metric in m.RETRIEVAL_METRICS.values():
        assert 0.0 <= metric(ranked, qrels, k) <= 1.0 + 1e-12
    assert m.recall_at_k(ranked, qrels, k) <= m.recall_at_k(ranked, qrels, k + 1)
    assert m.hit_at_k(ranked, qrels, k) <= m.hit_at_k(ranked, qrels, k + 1)
    assert (m.mrr_at_k(ranked, qrels, k) > 0) == (m.hit_at_k(ranked, qrels, k) == 1.0)


@given(qrels=grades.filter(lambda g: any(v > 0 for v in g.values())))
def test_a_perfect_ranking_scores_one(qrels: dict[str, int]) -> None:
    ideal = sorted((d for d, g in qrels.items() if g > 0), key=lambda d: -qrels[d])
    k = len(ideal)
    assert m.ndcg_at_k(ideal, qrels, k) == pytest.approx(1.0)
    assert m.recall_at_k(ideal, qrels, k) == 1.0
    assert m.average_precision_at_k(ideal, qrels, k) == pytest.approx(1.0)


def test_all_gold_and_unique_in_order() -> None:
    assert m.all_gold_at_k(["a", "b", "c"], ["c", "a"], 3) == 1.0
    assert m.all_gold_at_k(["a", "b", "c"], ["c", "a"], 2) == 0.0
    assert m.all_gold_at_k(["a"], [], 1) == 0.0
    assert m.unique_in_order(["d1", "d2", "d1", "d3", "d2"]) == ["d1", "d2", "d3"]


def test_answer_normalization_exact_match_and_f1() -> None:
    assert m.normalize_answer("  The Eiffel-Tower, in PARIS! ") == "eiffeltower in paris"
    assert m.exact_match("the Ledger database", ["Ledger Database."]) == 1.0
    assert m.exact_match("Ledger", ["Ledger database"]) == 0.0
    assert m.exact_match("anything", []) == 0.0
    # prediction "team lyra maintains it" vs reference "team lyra": overlap 2,
    # precision 2/4, recall 2/2 -> F1 = 2 * 0.5 * 1 / 1.5 = 2/3.
    assert m.token_f1("Team Lyra maintains it", ["Team Lyra"]) == pytest.approx(2 / 3)
    assert m.token_f1("yes", ["no", "yes"]) == 1.0  # best reference counts
    assert m.token_f1("", ["yes"]) == 0.0
    assert m.token_f1("", [""]) == 1.0
    assert m.token_f1("the a an", ["the"]) == 1.0  # both normalize to empty
    assert m.token_f1("red red", ["red blue"]) == pytest.approx(0.5)  # clipped counts


def test_contains_reference_matches_whole_tokens() -> None:
    assert m.contains_reference("It is led by Ines Okafor.", ["Ines Okafor"]) == 1.0
    assert m.contains_reference("There are 35 days of retention.", ["35 days"]) == 1.0
    assert m.contains_reference("It happened in 1350.", ["35"]) == 0.0  # not inside a token
    assert m.contains_reference("anything", [""]) == 0.0
    assert m.contains_reference("anything", []) == 0.0


def test_set_precision_recall_f1() -> None:
    assert m.set_precision_recall_f1(["a", "b", "c"], ["a", "d"]) == pytest.approx(
        (1 / 3, 0.5, 0.4)
    )
    assert m.set_precision_recall_f1([], ["a"]) == (0.0, 0.0, 0.0)
    assert m.set_precision_recall_f1(["a"], []) == (0.0, 0.0, 0.0)
    assert m.set_precision_recall_f1([], []) == (1.0, 1.0, 1.0)
    assert m.set_precision_recall_f1(["a", "a"], ["a"]) == (1.0, 1.0, 1.0)


def test_abstention_metrics() -> None:
    # (answerable, abstained): 3 answerable (1 wrongly abstained), 2 unanswerable (1 answered).
    outcomes = [(True, False), (True, False), (True, True), (False, True), (False, False)]
    result = m.abstention_metrics(outcomes)
    assert result["precision"] == pytest.approx(1 / 2)  # 1 of 2 abstentions was right
    assert result["recall"] == pytest.approx(1 / 2)  # 1 of 2 unanswerable abstained
    assert result["false_answer_rate"] == pytest.approx(1 / 2)
    assert result["missed_answer_rate"] == pytest.approx(1 / 3)
    empty = m.abstention_metrics([(True, False)])
    assert empty == {
        "precision": None,
        "recall": None,
        "false_answer_rate": None,
        "missed_answer_rate": 0.0,
    }


def test_mean_and_percentiles() -> None:
    assert m.mean([]) is None
    assert m.mean([1.0, 2.0, 6.0]) == 3.0
    values = [10.0, 20.0, 30.0, 40.0]
    assert m.percentile(values, 0) == 10.0
    assert m.percentile(values, 50) == 25.0
    assert m.percentile(values, 95) == pytest.approx(38.5)
    assert m.percentile(values, 100) == 40.0
    assert m.percentile([7.0], 99) == 7.0
    assert m.percentile([], 50) is None
    with pytest.raises(ValueError, match="between 0 and 100"):
        m.percentile(values, 101)


def test_bootstrap_interval_is_seeded_and_sensible() -> None:
    differences = [0.2, 0.1, 0.3, 0.25, 0.15, 0.2, 0.1, 0.3]
    interval = m.bootstrap_mean_ci(differences, resamples=1000, seed=3)
    assert interval is not None
    lower, upper = interval
    assert 0.1 <= lower < sum(differences) / len(differences) < upper <= 0.3
    assert m.bootstrap_mean_ci(differences, resamples=1000, seed=3) == interval
    assert m.bootstrap_mean_ci([0.5] * 10) == (0.5, 0.5)
    assert m.bootstrap_mean_ci([1.0]) is None
    around_zero = m.bootstrap_mean_ci([0.5, -0.5, 0.4, -0.4, 0.1, -0.1], resamples=1000)
    assert around_zero is not None
    assert around_zero[0] < 0 < around_zero[1]
