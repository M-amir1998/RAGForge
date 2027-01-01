"""In-memory Okapi BM25 index.

Scoring (Robertson/Sparck Jones BM25 with the non-negative IDF used by Lucene):

    idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    score(q, d) = sum over unique query terms t of
                  idf(t) * tf(t, d) * (k1 + 1)
                  / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))

``N`` is the number of chunks, ``df`` the number of chunks containing the
term, ``|d|`` the chunk length in terms and ``avgdl`` the mean length.
Tokenization is :func:`ragforge.text.lexical_terms` (case/diacritic folding,
optional stopword removal, light plural stemming) for both chunks and queries.

The index supports incremental upsert and delete; statistics are exact after
every change. It is not persisted: it is rebuilt from the chunk store on open.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter
from collections.abc import Iterable, Sequence

from ragforge.contracts.models import Chunk, MetadataValue
from ragforge.contracts.protocols import Filters, ScoredIds
from ragforge.text.tokenize import lexical_terms


def chunk_payload(chunk: Chunk) -> dict[str, MetadataValue]:
    """Fields a filter can match on."""
    return {**chunk.metadata, "document_id": chunk.document_id, "source": chunk.source}


def matches(payload: dict[str, MetadataValue], filters: Filters | None) -> bool:
    if not filters:
        return True
    return all(payload.get(key) == value for key, value in filters.items())


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75, remove_stopwords: bool = True) -> None:
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires k1 >= 0 and 0 <= b <= 1")
        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords
        self._postings: dict[str, dict[str, int]] = {}
        self._terms: dict[str, Counter[str]] = {}
        self._lengths: dict[str, int] = {}
        self._payloads: dict[str, dict[str, MetadataValue]] = {}
        self._total_length = 0

    def _analyze(self, text: str) -> list[str]:
        return lexical_terms(text, remove_stopwords=self.remove_stopwords)

    def upsert(self, chunks: Sequence[Chunk]) -> None:
        for chunk in chunks:
            self._remove(chunk.chunk_id)
            counts = Counter(self._analyze(chunk.text))
            length = sum(counts.values())
            self._terms[chunk.chunk_id] = counts
            self._lengths[chunk.chunk_id] = length
            self._payloads[chunk.chunk_id] = chunk_payload(chunk)
            self._total_length += length
            for term, frequency in counts.items():
                self._postings.setdefault(term, {})[chunk.chunk_id] = frequency

    def delete(self, chunk_ids: Iterable[str]) -> None:
        for chunk_id in chunk_ids:
            self._remove(chunk_id)

    def _remove(self, chunk_id: str) -> None:
        counts = self._terms.pop(chunk_id, None)
        if counts is None:
            return
        self._total_length -= self._lengths.pop(chunk_id)
        del self._payloads[chunk_id]
        for term in counts:
            postings = self._postings[term]
            del postings[chunk_id]
            if not postings:
                del self._postings[term]

    def count(self) -> int:
        return len(self._lengths)

    def document_frequency(self, term: str) -> int:
        return len(self._postings.get(term, ()))

    def idf(self, term: str) -> float:
        df = self.document_frequency(term)
        return math.log(1.0 + (self.count() - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int, filters: Filters | None = None) -> ScoredIds:
        if k <= 0:
            raise ValueError("k must be positive")
        total = self.count()
        if total == 0:
            return []
        average = self._total_length / total or 1.0
        scores: dict[str, float] = {}
        # dict.fromkeys keeps first-seen order while de-duplicating query terms.
        for term in dict.fromkeys(self._analyze(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for chunk_id, frequency in postings.items():
                norm = self.k1 * (1.0 - self.b + self.b * self._lengths[chunk_id] / average)
                gain = idf * frequency * (self.k1 + 1.0) / (frequency + norm)
                scores[chunk_id] = scores.get(chunk_id, 0.0) + gain
        candidates = (
            (score, chunk_id)
            for chunk_id, score in scores.items()
            if score > 0.0 and matches(self._payloads[chunk_id], filters)
        )
        # Highest score first; equal scores are ordered by ascending chunk id so
        # results do not depend on insertion order.
        best = heapq.nsmallest(k, candidates, key=lambda item: (-item[0], item[1]))
        return [(chunk_id, score) for score, chunk_id in best]
