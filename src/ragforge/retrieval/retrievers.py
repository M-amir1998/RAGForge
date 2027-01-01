"""First-stage retrievers: BM25, dense and hybrid (RRF)."""

from __future__ import annotations

import time

from ragforge.contracts.models import RetrievalResult, RetrievalScore, RetrievedChunk, ScoreKind
from ragforge.contracts.protocols import (
    ChunkLookup,
    DenseIndex,
    Embedder,
    Filters,
    Retriever,
    ScoredIds,
    SparseIndex,
)
from ragforge.retrieval.fusion import fuse_hits


def _require_positive(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be positive")


def _to_hits(
    scored: ScoredIds, lookup: ChunkLookup, kind: ScoreKind, retriever: str
) -> tuple[RetrievedChunk, ...]:
    chunks = {chunk.chunk_id: chunk for chunk in lookup.get_chunks([cid for cid, _ in scored])}
    hits: list[RetrievedChunk] = []
    for chunk_id, score in scored:
        chunk = chunks.get(chunk_id)
        if chunk is None:  # index entry without a stored chunk: skip, never invent
            continue
        hits.append(
            RetrievedChunk(
                chunk=chunk,
                score=RetrievalScore(value=score, kind=kind),
                rank=len(hits) + 1,
                retriever=retriever,
            )
        )
    return tuple(hits)


class BM25Retriever:
    name = "bm25"

    def __init__(self, index: SparseIndex, lookup: ChunkLookup) -> None:
        self._index = index
        self._lookup = lookup

    def retrieve(self, query: str, k: int, filters: Filters | None = None) -> RetrievalResult:
        _require_positive(k)
        started = time.perf_counter()
        scored = self._index.search(query, k, filters) if query.strip() else []
        hits = _to_hits(scored, self._lookup, ScoreKind.BM25, self.name)
        return RetrievalResult(
            query=query,
            retriever=self.name,
            hits=hits,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )


class DenseRetriever:
    name = "dense"

    def __init__(self, index: DenseIndex, embedder: Embedder, lookup: ChunkLookup) -> None:
        self._index = index
        self._embedder = embedder
        self._lookup = lookup

    def retrieve(self, query: str, k: int, filters: Filters | None = None) -> RetrievalResult:
        _require_positive(k)
        started = time.perf_counter()
        scored: ScoredIds = []
        if query.strip() and self._index.count():
            scored = self._index.search(self._embedder.embed_query(query), k, filters)
        hits = _to_hits(scored, self._lookup, ScoreKind.COSINE, self.name)
        return RetrievalResult(
            query=query,
            retriever=self.name,
            hits=hits,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )


class HybridRetriever:
    """Runs a sparse and a dense retriever independently and fuses their ranks.

    Each retriever contributes ``candidate_k`` hits; the fused list is cut to
    ``k``. Set a weight to 0 to ablate one side without changing the code path.
    """

    name = "hybrid"

    def __init__(
        self,
        sparse: Retriever,
        dense: Retriever,
        *,
        candidate_k: int = 20,
        rrf_k: int = 60,
        sparse_weight: float = 1.0,
        dense_weight: float = 1.0,
    ) -> None:
        self._sparse = sparse
        self._dense = dense
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.weights = {sparse.name: sparse_weight, dense.name: dense_weight}

    def retrieve(self, query: str, k: int, filters: Filters | None = None) -> RetrievalResult:
        _require_positive(k)
        started = time.perf_counter()
        depth = max(k, self.candidate_k)
        sparse = self._sparse.retrieve(query, depth, filters)
        dense = self._dense.retrieve(query, depth, filters)
        hits = fuse_hits(
            {self._sparse.name: sparse.hits, self._dense.name: dense.hits},
            k=self.rrf_k,
            weights=self.weights,
            retriever=self.name,
            limit=k,
        )
        return RetrievalResult(
            query=query,
            retriever=self.name,
            hits=tuple(hits),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )
