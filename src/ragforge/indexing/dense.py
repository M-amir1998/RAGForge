"""Exact dense index on NumPy (the reference backend).

Vectors are L2-normalized on insert and at query time, so the dot product used
for scoring is cosine similarity in [-1, 1]. Search is a brute-force matrix
product: exact, simple, and fast enough for the corpus sizes a laptop handles
(100k x 384 float32 vectors are about 150 MB and a query takes a few
milliseconds). ``max_vectors`` bounds memory explicitly.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from ragforge.contracts.errors import DimensionMismatchError, EmbeddingError, LimitExceededError
from ragforge.contracts.models import Chunk, MetadataValue
from ragforge.contracts.protocols import Filters, Matrix, ScoredIds, Vector
from ragforge.indexing.bm25 import chunk_payload, matches


def validate_vectors(vectors: Matrix, expected_rows: int, dimension: int) -> Matrix:
    """Check shape and finiteness; return a float32 C-contiguous array."""
    array = np.asarray(vectors)
    if array.ndim != 2 or array.shape[0] != expected_rows:
        raise EmbeddingError(
            f"expected a matrix with {expected_rows} rows, got shape {array.shape}"
        )
    if array.shape[1] != dimension:
        raise DimensionMismatchError(
            f"vectors have dimension {array.shape[1]}, index expects {dimension}"
        )
    if not np.issubdtype(array.dtype, np.floating):
        raise EmbeddingError(f"vectors must be floating point, got dtype {array.dtype}")
    if not np.isfinite(array).all():
        raise EmbeddingError("vectors contain NaN or infinite values")
    return np.ascontiguousarray(array, dtype=np.float32)


def l2_normalize(vectors: Matrix) -> Matrix:
    """Scale rows to unit length; all-zero rows are left as zeros."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    normalized: Matrix = (vectors / norms).astype(np.float32, copy=False)
    return normalized


class NumpyDenseIndex:
    def __init__(self, dimension: int, max_vectors: int = 250_000) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self.max_vectors = max_vectors
        self._matrix = np.empty((0, dimension), dtype=np.float32)
        self._size = 0
        self._ids: list[str] = []
        self._rows: dict[str, int] = {}
        self._payloads: list[dict[str, MetadataValue]] = []

    def upsert(self, chunks: Sequence[Chunk], vectors: Matrix) -> None:
        # Validate everything first so a bad batch leaves the index untouched.
        checked = l2_normalize(validate_vectors(vectors, len(chunks), self.dimension))
        new_ids = {chunk.chunk_id for chunk in chunks} - self._rows.keys()
        if self._size + len(new_ids) > self.max_vectors:
            raise LimitExceededError(
                f"dense index is limited to {self.max_vectors} vectors "
                f"(has {self._size}, batch adds {len(new_ids)})"
            )
        self._reserve(self._size + len(new_ids))
        for position, chunk in enumerate(chunks):
            row = self._rows.get(chunk.chunk_id)
            if row is None:
                row = self._size
                self._size += 1
                self._rows[chunk.chunk_id] = row
                self._ids.append(chunk.chunk_id)
                self._payloads.append({})
            self._matrix[row] = checked[position]
            self._payloads[row] = chunk_payload(chunk)

    def _reserve(self, needed: int) -> None:
        if needed <= len(self._matrix):
            return
        capacity = max(needed, 2 * len(self._matrix), 64)
        grown = np.empty((capacity, self.dimension), dtype=np.float32)
        grown[: self._size] = self._matrix[: self._size]
        self._matrix = grown

    def delete(self, chunk_ids: Iterable[str]) -> None:
        for chunk_id in chunk_ids:
            row = self._rows.pop(chunk_id, None)
            if row is None:
                continue
            last = self._size - 1
            if row != last:  # move the last row into the hole to stay compact
                self._matrix[row] = self._matrix[last]
                self._ids[row] = self._ids[last]
                self._payloads[row] = self._payloads[last]
                self._rows[self._ids[row]] = row
            self._ids.pop()
            self._payloads.pop()
            self._size = last

    def search(self, vector: Vector, k: int, filters: Filters | None = None) -> ScoredIds:
        if k <= 0:
            raise ValueError("k must be positive")
        query = l2_normalize(validate_vectors(np.asarray(vector)[None, :], 1, self.dimension))[0]
        if self._size == 0:
            return []
        scores = self._matrix[: self._size] @ query
        if filters:
            rows = np.fromiter(
                (row for row in range(self._size) if matches(self._payloads[row], filters)),
                dtype=np.int64,
            )
        else:
            rows = np.arange(self._size, dtype=np.int64)
        if rows.size == 0:
            return []
        if rows.size > k:
            # Keep everything tied with the k-th best score so that the final
            # ordering by (score, id) is deterministic at the cut-off.
            candidate_scores = scores[rows]
            threshold = np.partition(candidate_scores, rows.size - k)[rows.size - k]
            rows = rows[candidate_scores >= threshold]
        ranked = sorted((-float(scores[row]), self._ids[row]) for row in rows)[:k]
        return [(chunk_id, -negative) for negative, chunk_id in ranked]

    def count(self) -> int:
        return self._size

    def memory_bytes(self) -> int:
        return int(self._matrix.nbytes)

    def close(self) -> None:
        self._matrix = np.empty((0, self.dimension), dtype=np.float32)
        self._size = 0
        self._ids.clear()
        self._rows.clear()
        self._payloads.clear()
