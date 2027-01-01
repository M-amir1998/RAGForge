"""Qdrant dense index backend (``qdrant`` extra).

Works with Qdrant's embedded local mode (a directory on disk or in memory, no
server and no Docker) and with a Qdrant server reached by URL. The SQLite
store stays the source of truth: vectors in Qdrant can always be rebuilt from
it with ``ragforge index rebuild``. Qdrant is outside the SQLite transaction,
so after a crash the two can differ until the next open reconciles them (the
corpus index re-pushes all vectors when the counts do not match).

Point ids: Qdrant accepts only unsigned integers or UUIDs, so each chunk id
is mapped to a UUIDv5 and the original id is kept in the payload.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Sequence
from typing import Any

from ragforge.contracts.errors import IndexStateError, MissingExtraError
from ragforge.contracts.models import Chunk
from ragforge.contracts.protocols import Filters, Matrix, ScoredIds, Vector
from ragforge.indexing.bm25 import chunk_payload
from ragforge.indexing.dense import l2_normalize, validate_vectors

_NAMESPACE = uuid.UUID("6f0e4c2a-7d55-4b8e-9a53-2f5c1d1b7a10")
_ID_FIELD = "_chunk_id"
_UPSERT_BATCH = 256
#: Extra results requested so that ties at the cut-off can be ordered by id.
_TIE_MARGIN = 16


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


def _models() -> Any:
    try:
        from qdrant_client import models
    except ImportError as exc:
        raise MissingExtraError("the Qdrant dense backend", "qdrant") from exc
    return models


def make_client(
    *, path: str | None = None, url: str | None = None, api_key: str | None = None
) -> Any:
    """Create a Qdrant client: server (``url``), on-disk local mode (``path``)
    or an in-memory instance when neither is given."""
    try:
        from qdrant_client import QdrantClient
    except ImportError as exc:
        raise MissingExtraError("the Qdrant dense backend", "qdrant") from exc
    if url:
        return QdrantClient(url=url, api_key=api_key)
    if path:
        return QdrantClient(path=path)
    return QdrantClient(location=":memory:")


class QdrantDenseIndex:
    """Cosine-similarity index stored in a Qdrant collection.

    Equality filters are translated to Qdrant payload conditions and applied
    by Qdrant itself. Vectors are normalized before upload, like the NumPy
    backend, so scores are comparable between the two.
    """

    def __init__(self, client: Any, collection: str, dimension: int) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self._client = client
        self.collection = collection
        self.dimension = dimension
        models = _models()
        if not client.collection_exists(collection):
            client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
            )
            return
        existing = client.get_collection(collection).config.params.vectors
        size = getattr(existing, "size", None)
        if size != dimension:
            raise IndexStateError(
                f"Qdrant collection {collection!r} holds {size}-dimensional vectors, "
                f"but the configured embedding model produces {dimension}"
            )

    def upsert(self, chunks: Sequence[Chunk], vectors: Matrix) -> None:
        checked = l2_normalize(validate_vectors(vectors, len(chunks), self.dimension))
        models = _models()
        for start in range(0, len(chunks), _UPSERT_BATCH):
            points = [
                models.PointStruct(
                    id=_point_id(chunk.chunk_id),
                    vector=checked[start + offset].tolist(),
                    payload={**chunk_payload(chunk), _ID_FIELD: chunk.chunk_id},
                )
                for offset, chunk in enumerate(chunks[start : start + _UPSERT_BATCH])
            ]
            self._client.upsert(collection_name=self.collection, points=points, wait=True)

    def delete(self, chunk_ids: Iterable[str]) -> None:
        ids = [_point_id(chunk_id) for chunk_id in chunk_ids]
        if not ids:
            return
        models = _models()
        self._client.delete(
            collection_name=self.collection,
            points_selector=models.PointIdsList(points=ids),
            wait=True,
        )

    def search(self, vector: Vector, k: int, filters: Filters | None = None) -> ScoredIds:
        if k <= 0:
            raise ValueError("k must be positive")
        import numpy as np

        query = l2_normalize(validate_vectors(np.asarray(vector)[None, :], 1, self.dimension))[0]
        models = _models()
        condition = None
        if filters:
            condition = models.Filter(
                must=[
                    models.FieldCondition(key=key, match=models.MatchValue(value=value))
                    for key, value in filters.items()
                ]
            )
        response = self._client.query_points(
            collection_name=self.collection,
            query=query.tolist(),
            limit=k + _TIE_MARGIN,
            query_filter=condition,
            with_payload=[_ID_FIELD],
        )
        scored = [(str(point.payload[_ID_FIELD]), float(point.score)) for point in response.points]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]

    def count(self) -> int:
        return int(self._client.count(collection_name=self.collection, exact=True).count)

    def close(self) -> None:
        self._client.close()
