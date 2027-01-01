"""Second-stage rerankers.

Three options, from free to expensive:

* :class:`LexicalReranker` - query-term coverage; no model, deterministic.
* :class:`MMRReranker` - Maximal Marginal Relevance (Carbonell & Goldstein,
  SIGIR 1998) for diversity; no model, deterministic.
* :class:`CrossEncoderReranker` - a real cross-encoder scoring each
  (query, passage) pair; needs the ``embeddings`` extra.

All of them de-duplicate their input by chunk id, return a subset of it and
renumber ranks from 1.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ragforge.contracts.errors import MissingExtraError, ProviderError
from ragforge.contracts.models import RetrievalScore, RetrievedChunk, ScoreKind
from ragforge.text.tokenize import lexical_terms


def unique_hits(hits: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    """Drop repeated chunks, keeping the first (best-ranked) occurrence."""
    seen: set[str] = set()
    unique: list[RetrievedChunk] = []
    for hit in hits:
        if hit.chunk.chunk_id not in seen:
            seen.add(hit.chunk.chunk_id)
            unique.append(hit)
    return unique


def _renumber(
    scored: Sequence[tuple[RetrievedChunk, float]], kind: ScoreKind, name: str
) -> list[RetrievedChunk]:
    return [
        hit.model_copy(
            update={
                "score": RetrievalScore(value=score, kind=kind),
                "rank": rank,
                "retriever": f"{hit.retriever}+{name}",
            }
        )
        for rank, (hit, score) in enumerate(scored, start=1)
    ]


def _check_top_n(top_n: int) -> None:
    if top_n <= 0:
        raise ValueError("top_n must be positive")


class LexicalReranker:
    """Orders candidates by the share of distinct query terms they contain.

    Score = covered query terms / query terms, in [0, 1]. Ties keep the
    first-stage order, so the reranker never shuffles equally good candidates.
    """

    name = "lexical"

    def rerank(
        self, query: str, hits: Sequence[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]:
        _check_top_n(top_n)
        terms = set(lexical_terms(query))
        scored: list[tuple[RetrievedChunk, float]] = []
        for hit in unique_hits(hits):
            covered = terms & set(lexical_terms(hit.chunk.text))
            scored.append((hit, len(covered) / len(terms) if terms else 0.0))
        order = sorted(range(len(scored)), key=lambda i: (-scored[i][1], i))
        return _renumber([scored[i] for i in order[:top_n]], ScoreKind.LEXICAL, self.name)


class MMRReranker:
    """Maximal Marginal Relevance over lexical similarity.

    Iteratively selects the candidate maximizing

        lambda * relevance(d) - (1 - lambda) * max over selected s of sim(d, s)

    ``relevance`` is the candidate's first-stage rank mapped to (0, 1] as
    ``1 / rank`` position (rank-based, so it is independent of the score
    scale), and ``sim`` is the Jaccard similarity of the two chunks' term
    sets. ``lambda = 1`` keeps the input order; lower values trade relevance
    for diversity.
    """

    name = "mmr"

    def __init__(self, lambda_: float = 0.7) -> None:
        if not 0.0 <= lambda_ <= 1.0:
            raise ValueError("lambda must be between 0 and 1")
        self.lambda_ = lambda_

    def rerank(
        self, query: str, hits: Sequence[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]:
        _check_top_n(top_n)
        candidates = unique_hits(hits)
        term_sets = [set(lexical_terms(hit.chunk.text)) for hit in candidates]
        relevance = [1.0 / position for position in range(1, len(candidates) + 1)]
        remaining = list(range(len(candidates)))
        selected: list[int] = []
        scored: list[tuple[RetrievedChunk, float]] = []
        while remaining and len(selected) < top_n:
            best_index, best_value = remaining[0], float("-inf")
            for index in remaining:
                redundancy = max(
                    (jaccard(term_sets[index], term_sets[chosen]) for chosen in selected),
                    default=0.0,
                )
                value = self.lambda_ * relevance[index] - (1.0 - self.lambda_) * redundancy
                if value > best_value:  # strict: earlier candidates win ties
                    best_index, best_value = index, value
            remaining.remove(best_index)
            selected.append(best_index)
            scored.append((candidates[best_index], best_value))
        return _renumber(scored, ScoreKind.MMR, self.name)


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


class CrossEncoderReranker:
    """Scores (query, passage) pairs with a cross-encoder on the CPU.

    Only the first ``max_candidates`` hits are scored: cross-encoders cost one
    forward pass per pair, so the candidate limit is the main latency control.
    The model loads lazily on first use. ``model_factory`` is for tests.
    """

    name = "cross-encoder"

    def __init__(
        self,
        model: str,
        *,
        revision: str | None = None,
        max_candidates: int = 20,
        batch_size: int = 16,
        threads: int = 4,
        model_factory: Any | None = None,
    ) -> None:
        self.model_name = model
        self.revision = revision
        self.max_candidates = max_candidates
        self.batch_size = batch_size
        self.threads = threads
        self._factory = model_factory or _load_cross_encoder
        self._model: Any | None = None

    def rerank(
        self, query: str, hits: Sequence[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]:
        _check_top_n(top_n)
        candidates = unique_hits(hits)[: self.max_candidates]
        if not candidates:
            return []
        if self._model is None:
            self._model = self._factory(self.model_name, self.revision, self.threads)
        pairs = [(query, hit.chunk.text) for hit in candidates]
        raw = self._model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        scores = [float(value) for value in raw]
        if len(scores) != len(candidates) or any(score != score for score in scores):
            raise ProviderError(f"cross-encoder {self.model_name} returned unusable scores")
        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))
        ranked = [(candidates[i], scores[i]) for i in order[:top_n]]
        return _renumber(ranked, ScoreKind.RERANK, self.name)


def _load_cross_encoder(name: str, revision: str | None, threads: int) -> Any:
    try:
        import torch
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise MissingExtraError(f"cross-encoder {name!r}", "embeddings") from exc
    torch.set_num_threads(threads)
    return CrossEncoder(name, revision=revision, device="cpu")
