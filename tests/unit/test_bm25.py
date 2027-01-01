from __future__ import annotations

import math

import pytest

from ragforge.indexing import BM25Index
from tests.helpers import make_chunk


def corpus_index(**kwargs: float) -> BM25Index:
    index = BM25Index(**kwargs)  # type: ignore[arg-type]
    index.upsert(
        [
            make_chunk("c1", "gateway retry policy retry"),
            make_chunk("c2", "ledger backup policy"),
            make_chunk("c3", "scheduler lease renewal timing rules explained"),
        ]
    )
    return index


def test_score_matches_the_documented_formula() -> None:
    index = corpus_index(k1=1.2, b=0.75)
    # Manual computation for the query "retry": only c1 contains it, tf = 2.
    n, df, tf, length = 3, 1, 2, 4
    average = (4 + 3 + 6) / 3
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    expected = idf * tf * (1.2 + 1) / (tf + 1.2 * (1 - 0.75 + 0.75 * length / average))
    assert index.search("retry", 5) == [("c1", pytest.approx(expected))]


def test_multi_term_query_sums_term_scores_and_ignores_repeats() -> None:
    index = corpus_index()
    single = dict(index.search("policy", 5))
    both = dict(index.search("policy backup", 5))
    assert both["c1"] == pytest.approx(single["c1"])  # c1 has no "backup"
    assert both["c2"] > single["c2"]
    assert index.search("policy policy policy", 5) == index.search("policy", 5)


def test_rarer_terms_weigh_more_and_length_normalization_applies() -> None:
    index = corpus_index()
    assert index.idf("retry") > index.idf("policy")
    ranked = index.search("policy", 5)
    # Same tf, but c2 is shorter than c1, so it ranks first.
    assert [chunk_id for chunk_id, _ in ranked] == ["c2", "c1"]
    no_length = corpus_index(b=0.0)
    scores = dict(no_length.search("policy", 5))
    assert scores["c1"] == pytest.approx(scores["c2"])


def test_ties_are_broken_by_chunk_id_not_insertion_order() -> None:
    index = BM25Index()
    index.upsert([make_chunk("b", "same text"), make_chunk("a", "same text")])
    assert [chunk_id for chunk_id, _ in index.search("same", 2)] == ["a", "b"]
    assert [chunk_id for chunk_id, _ in index.search("same", 1)] == ["a"]


def test_upsert_replaces_and_delete_restores_statistics() -> None:
    index = corpus_index()
    before = index.search("policy", 5)
    index.upsert([make_chunk("c4", "policy policy policy")])
    assert index.count() == 4
    assert index.document_frequency("policy") == 3
    index.delete(["c4", "unknown-id"])
    assert index.count() == 3
    assert index.search("policy", 5) == before  # statistics are restored exactly
    index.upsert([make_chunk("c1", "completely different words")])
    assert index.count() == 3
    assert index.search("retry", 5) == []
    assert index.document_frequency("gateway") == 0


def test_filters_match_payload_fields() -> None:
    index = BM25Index()
    index.upsert(
        [
            make_chunk("a", "retry policy", document_id="d1", metadata={"team": "orion"}),
            make_chunk("b", "retry policy", document_id="d2", metadata={"team": "vega"}),
        ]
    )
    assert [cid for cid, _ in index.search("retry", 5, {"team": "vega"})] == ["b"]
    assert [cid for cid, _ in index.search("retry", 5, {"document_id": "d1"})] == ["a"]
    assert [cid for cid, _ in index.search("retry", 5, {"source": "d2.md"})] == ["b"]
    assert index.search("retry", 5, {"team": "lyra"}) == []
    assert index.search("retry", 5, {"team": "vega", "document_id": "d1"}) == []


def test_edge_cases() -> None:
    assert BM25Index().search("anything", 3) == []
    index = corpus_index()
    assert index.search("", 3) == []
    assert index.search("the of and", 3) == []  # only stopwords
    assert index.search("unseen-term", 3) == []
    assert len(index.search("policy", 1)) == 1
    with pytest.raises(ValueError, match="k must be positive"):
        index.search("policy", 0)
    with pytest.raises(ValueError, match="BM25 requires"):
        BM25Index(b=2.0)


def test_unicode_and_identifier_queries() -> None:
    index = BM25Index()
    index.upsert(
        [
            make_chunk("u", "Übergabe happens at 09:00"),
            make_chunk("i", "set gateway.max_retries to 3 for HTTP-429"),
        ]
    )
    assert [cid for cid, _ in index.search("ubergabe", 2)] == ["u"]
    assert [cid for cid, _ in index.search("MAX_RETRIES", 2)] == ["i"]
    assert [cid for cid, _ in index.search("http 429", 2)] == ["i"]
