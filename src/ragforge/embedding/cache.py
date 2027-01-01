"""Bounded in-memory cache for query embeddings."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Sequence

from ragforge.contracts.models import EmbeddingIdentity
from ragforge.contracts.protocols import Embedder, Matrix, Vector


class CachedEmbedder:
    """LRU cache in front of ``embed_query``.

    Only query vectors are cached (document vectors live in the index store).
    Keys are the exact query strings for one embedder instance, so a model or
    revision change can never serve stale vectors. The cache holds user
    queries in process memory only; it is never written to disk. Call
    :meth:`clear` to drop it, or set the size to 0 to disable it.
    """

    def __init__(self, inner: Embedder, max_entries: int) -> None:
        self._inner = inner
        self._max = max_entries
        self._entries: OrderedDict[str, Vector] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @property
    def identity(self) -> EmbeddingIdentity:
        return self._inner.identity

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> Vector:
        if self._max <= 0:
            return self._inner.embed_query(text)
        with self._lock:
            cached = self._entries.get(text)
            if cached is not None:
                self._entries.move_to_end(text)
                self.hits += 1
                return cached
            self.misses += 1
        vector = self._inner.embed_query(text)
        vector.setflags(write=False)
        with self._lock:
            self._entries[text] = vector
            while len(self._entries) > self._max:
                self._entries.popitem(last=False)
        return vector

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def close(self) -> None:
        self.clear()
        self._inner.close()
