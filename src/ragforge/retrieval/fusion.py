"""Rank fusion.

Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, SIGIR 2009) combines
ranked lists using only ranks, never raw scores, so BM25 scores (unbounded)
and cosine similarities (in [-1, 1]) can be fused without pretending they
share a scale:

    RRF(d) = sum over lists i containing d of  w_i / (k + rank_i(d))

``rank`` is 1-based, ``k`` (default 60, the value from the paper) damps the
influence of top ranks, and ``w_i`` is an optional per-list weight (1.0
reproduces the original formula). A document missing from a list simply
contributes nothing for that list.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ragforge.contracts.models import RetrievalScore, RetrievedChunk, ScoreKind


def rrf_scores(
    rankings: Mapping[str, Sequence[str]],
    *,
    k: int = 60,
    weights: Mapping[str, float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse ranked id lists. Returns ``(id, score)`` sorted best first, ties by id.

    An id repeated inside one list counts only at its best (first) rank.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[str, float] = {}
    for name, ranking in rankings.items():
        weight = 1.0 if weights is None else weights.get(name, 1.0)
        if weight < 0:
            raise ValueError("fusion weights must not be negative")
        seen: set[str] = set()
        rank = 0
        for item in ranking:
            if item in seen:
                continue
            seen.add(item)
            rank += 1
            if weight:
                scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def fuse_hits(
    results: Mapping[str, Sequence[RetrievedChunk]],
    *,
    k: int = 60,
    weights: Mapping[str, float] | None = None,
    retriever: str = "hybrid",
    limit: int | None = None,
) -> list[RetrievedChunk]:
    """RRF over hit lists, keeping each chunk's rank in every input list."""
    by_id = {hit.chunk.chunk_id: hit.chunk for hits in results.values() for hit in hits}
    ranks: dict[str, dict[str, int]] = {}
    for name, hits in results.items():
        for position, hit in enumerate(hits, start=1):
            ranks.setdefault(hit.chunk.chunk_id, {}).setdefault(name, position)
    fused = rrf_scores(
        {name: [hit.chunk.chunk_id for hit in hits] for name, hits in results.items()},
        k=k,
        weights=weights,
    )
    if limit is not None:
        fused = fused[:limit]
    return [
        RetrievedChunk(
            chunk=by_id[chunk_id],
            score=RetrievalScore(value=score, kind=ScoreKind.RRF),
            rank=rank,
            retriever=retriever,
            component_ranks=ranks[chunk_id],
        )
        for rank, (chunk_id, score) in enumerate(fused, start=1)
    ]
