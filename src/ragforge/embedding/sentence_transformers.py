"""CPU embedding with Sentence Transformers (``embeddings`` extra)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ragforge.contracts.errors import EmbeddingError, MissingExtraError
from ragforge.contracts.models import EmbeddingIdentity
from ragforge.contracts.protocols import Matrix, Vector


class SentenceTransformerEmbedder:
    """Wraps a ``SentenceTransformer`` model pinned to the CPU.

    The model is loaded on first use, not at import or construction time, so
    building a pipeline object never triggers a download. ``threads`` caps
    PyTorch intra-op threads; ``batch_size`` bounds peak memory. Pin
    ``revision`` (a commit hash on the Hugging Face Hub) for reproducible runs.

    ``model_factory`` exists for tests: it receives ``(name, revision)`` and
    returns an object with ``encode`` and ``get_embedding_dimension`` (or the
    older ``get_sentence_embedding_dimension``).
    """

    def __init__(
        self,
        model: str,
        *,
        revision: str | None = None,
        batch_size: int = 32,
        threads: int = 4,
        query_prefix: str = "",
        document_prefix: str = "",
        model_factory: Any | None = None,
    ) -> None:
        self.model_name = model
        self.revision = revision
        self.batch_size = batch_size
        self.threads = threads
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self._factory = model_factory or _load_sentence_transformer
        self._model: Any | None = None
        self._identity: EmbeddingIdentity | None = None

    @property
    def identity(self) -> EmbeddingIdentity:
        if self._identity is None:
            model = self._ensure_model()
            # Renamed in newer sentence-transformers releases; support both.
            getter = getattr(model, "get_embedding_dimension", None)
            dimension = getter() if getter else model.get_sentence_embedding_dimension()
            if not isinstance(dimension, int) or dimension <= 0:
                raise EmbeddingError(f"model {self.model_name} reports no embedding dimension")
            self._identity = EmbeddingIdentity(
                name=self.model_name,
                revision=self.revision,
                dimension=dimension,
                normalized=True,
                kind="neural",
            )
        return self._identity

    def _ensure_model(self) -> Any:
        if self._model is None:
            self._model = self._factory(self.model_name, self.revision, self.threads)
        return self._model

    def _encode(self, texts: list[str]) -> Matrix:
        vectors = self._ensure_model().encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape != (len(texts), self.identity.dimension):
            raise EmbeddingError(
                f"model returned shape {matrix.shape}, expected "
                f"({len(texts)}, {self.identity.dimension})"
            )
        return matrix

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        if not texts:
            return np.zeros((0, self.identity.dimension), dtype=np.float32)
        return self._encode([self.document_prefix + text for text in texts])

    def embed_query(self, text: str) -> Vector:
        vector: Vector = self._encode([self.query_prefix + text])[0]
        return vector

    def close(self) -> None:
        self._model = None


def _load_sentence_transformer(name: str, revision: str | None, threads: int) -> Any:
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise MissingExtraError(f"embedding model {name!r}", "embeddings") from exc
    torch.set_num_threads(threads)
    return SentenceTransformer(name, revision=revision, device="cpu")
