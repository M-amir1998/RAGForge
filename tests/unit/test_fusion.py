from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ragforge.contracts.models import RetrievalScore, RetrievedChunk, ScoreKind
from ragforge.retrieval import fuse_hits, rrf_scores
from tests.helpers import make_chunk


def hits(name: str, ids: list[str]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=make_chunk(chunk_id, chunk_id),
            score=RetrievalScore(value=100.0 - rank, kind=ScoreKind.BM25),
            rank=rank,
            retriever=name,
        )
        for rank, chunk_id in enumerate(ids, start=1)
    ]


def test_rrf_matches_hand_computed_scores() -> None:
    fused = dict(rrf_scores({"bm25": ["a", "b", "c"], "dense": ["b", "d"]}, k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63)
    assert fused["d"] == pytest.approx(1 / 62)
    order = [item for item, _ in rrf_scores({"bm25": ["a", "b", "c"], "dense": ["b", "d"]})]
    assert order == ["b", "a", "d", "c"]


def test_weights_scale_lists_and_zero_removes_one() -> None:
    rankings = {"bm25": ["a", "b"], "dense": ["b", "a"]}
    assert [i for i, _ in rrf_scores(rankings, k=1, weights={"bm25": 2.0, "dense": 1.0})] == [
        "a",
        "b",
    ]
    assert [i for i, _ in rrf_scores(rankings, k=1, weights={"bm25": 1.0, "dense": 2.0})] == [
        "b",
        "a",
    ]
    only_sparse = rrf_scores(rankings, k=1, weights={"dense": 0.0})
    assert only_sparse == [("a", pytest.approx(0.5)), ("b", pytest.approx(1 / 3))]
    with pytest.raises(ValueError, match="negative"):
        rrf_scores(rankings, weights={"bm25": -1.0})
    with pytest.raises(ValueError, match="k must be positive"):
        rrf_scores(rankings, k=0)


def test_ties_break_by_id_and_duplicates_count_once() -> None:
    assert [i for i, _ in rrf_scores({"x": ["b"], "y": ["a"]})] == ["a", "b"]
    repeated = dict(rrf_scores({"x": ["a", "a", "b"]}, k=10))
    assert repeated["a"] == pytest.approx(1 / 11)
    assert repeated["b"] == pytest.approx(1 / 12)  # "b" is rank 2, not 3
    assert rrf_scores({}) == []
    assert rrf_scores({"x": []}) == []


ids = st.lists(st.sampled_from(list("abcdefgh")), max_size=8)


@given(first=ids, second=ids, k=st.integers(min_value=1, max_value=100))
def test_rrf_properties(first: list[str], second: list[str], k: int) -> None:
    fused = rrf_scores({"x": first, "y": second}, k=k)
    items = [item for item, _ in fused]
    scores = [score for _, score in fused]
    assert sorted(items) == sorted(set(first) | set(second))  # union, no duplicates
    assert scores == sorted(scores, reverse=True)
    assert all(0 < score <= 2 / (k + 1) for score in scores)
    swapped = rrf_scores({"y": second, "x": first}, k=k)
    assert [item for item, _ in swapped] == items  # independent of list order
    assert [score for _, score in swapped] == pytest.approx(scores)


@given(ranking=st.lists(st.sampled_from(list("abcdefgh")), unique=True, max_size=8))
def test_fusing_a_single_list_preserves_its_order(ranking: list[str]) -> None:
    assert [item for item, _ in rrf_scores({"only": ranking})] == ranking


def test_fuse_hits_keeps_component_ranks_and_applies_limit() -> None:
    fused = fuse_hits(
        {"bm25": hits("bm25", ["a", "b", "c"]), "dense": hits("dense", ["c", "a"])}, k=60, limit=2
    )
    assert [hit.chunk.chunk_id for hit in fused] == ["a", "c"]
    assert [hit.rank for hit in fused] == [1, 2]
    assert fused[0].component_ranks == {"bm25": 1, "dense": 2}
    assert fused[1].component_ranks == {"bm25": 3, "dense": 1}
    assert all(hit.score.kind is ScoreKind.RRF and hit.retriever == "hybrid" for hit in fused)
