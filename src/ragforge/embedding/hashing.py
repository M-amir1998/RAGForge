"""Deterministic test/demo embedder. NOT a semantic model.

It maps text to a vector by feature hashing of word terms and character
trigrams. Two texts are close only when they share words or word fragments, so
it behaves like a fuzzy lexical matcher. It exists so that the offline demo,
the test suite and CI exercise the full dense-retrieval code path without
downloading a model. Do not draw retrieval-quality conclusions from it.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from ragforge.contracts.models import EmbeddingIdentity
from ragforge.contracts.protocols import Matrix, Vector
from ragforge.text.tokenize import lexical_terms

_TRIGRAM_WEIGHT = 0.25


class HashingEmbedder:
    def __init__(self, dimension: int = 384) -> None:
        if dimension < 8:
            raise ValueError("dimension must be at least 8")
        self.identity = EmbeddingIdentity(
            name="ragforge/hashing-embedder",
            revision="v1",
            dimension=dimension,
            normalized=True,
            kind="test",
        )

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        matrix = np.zeros((len(texts), self.identity.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            self._fill(matrix[row], text)
        return matrix

    def embed_query(self, text: str) -> Vector:
        vector: Vector = self.embed_documents([text])[0]
        return vector

    def _fill(self, out: Vector, text: str) -> None:
        words: Counter[str] = Counter()
        trigrams: Counter[str] = Counter()
        for term in lexical_terms(text):
            words[f"w:{term}"] += 1
            padded = f"^{term}$"
            trigrams.update(f"c:{padded[i : i + 3]}" for i in range(len(padded) - 2))
        # Sublinear term frequency; character trigrams count a quarter of a word
        # so exact word matches dominate and fragments only break ties.
        for counts, scale in ((words, 1.0), (trigrams, _TRIGRAM_WEIGHT)):
            for feature, count in counts.items():
                # blake2b is stable across platforms and Python versions, unlike hash().
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.identity.dimension
                sign = 1.0 if digest[4] & 1 else -1.0
                out[bucket] += sign * scale * (1.0 + math.log(count))
        norm = float(np.linalg.norm(out))
        if norm > 0.0:
            out /= norm

    def close(self) -> None:
        """Nothing to release."""
