from __future__ import annotations

import numpy as np
import pytest

from ragforge.contracts.errors import DimensionMismatchError, EmbeddingError, LimitExceededError
from ragforge.embedding import CachedEmbedder, HashingEmbedder, SentenceTransformerEmbedder
from ragforge.indexing import NumpyDenseIndex
from tests.helpers import make_chunk


def vectors(*rows: list[float]) -> np.ndarray:  # type: ignore[type-arg]
    return np.array(rows, dtype=np.float32)


def small_index() -> NumpyDenseIndex:
    index = NumpyDenseIndex(2)
    index.upsert(
        [make_chunk("x", "x"), make_chunk("y", "y"), make_chunk("xy", "xy")],
        vectors([3.0, 0.0], [0.0, 2.0], [1.0, 1.0]),
    )
    return index


def test_scores_are_cosine_similarities() -> None:
    results = small_index().search(np.array([10.0, 0.0], dtype=np.float32), 3)
    assert [chunk_id for chunk_id, _ in results] == ["x", "xy", "y"]
    assert [score for _, score in results] == pytest.approx([1.0, 2**-0.5, 0.0], abs=1e-6)


def test_ties_are_broken_by_chunk_id_even_at_the_cutoff() -> None:
    index = NumpyDenseIndex(2)
    ids = ["d", "b", "a", "c"]
    index.upsert([make_chunk(i, i) for i in ids], vectors(*([[1.0, 0.0]] * 4)))
    query = np.array([1.0, 0.0], dtype=np.float32)
    assert [cid for cid, _ in index.search(query, 2)] == ["a", "b"]
    assert [cid for cid, _ in index.search(query, 10)] == ["a", "b", "c", "d"]


def test_upsert_replaces_and_delete_keeps_the_rest_intact() -> None:
    index = small_index()
    index.upsert([make_chunk("y", "y")], vectors([1.0, 0.0]))
    assert index.count() == 3
    query = np.array([1.0, 0.0], dtype=np.float32)
    assert {cid for cid, score in index.search(query, 3) if score > 0.99} == {"x", "y"}
    index.delete(["x", "missing"])
    assert index.count() == 2
    assert [cid for cid, _ in index.search(query, 3)] == ["y", "xy"]
    index.delete(["y", "xy"])
    assert index.search(query, 3) == []


def test_invalid_vectors_are_rejected_without_changing_the_index() -> None:
    index = small_index()
    chunk = [make_chunk("new", "new")]
    with pytest.raises(DimensionMismatchError, match="dimension 3, index expects 2"):
        index.upsert(chunk, vectors([1.0, 2.0, 3.0]))
    with pytest.raises(EmbeddingError, match="NaN or infinite"):
        index.upsert(chunk, vectors([float("nan"), 1.0]))
    with pytest.raises(EmbeddingError, match="NaN or infinite"):
        index.upsert(chunk, vectors([float("inf"), 1.0]))
    with pytest.raises(EmbeddingError, match="1 rows"):
        index.upsert(chunk, vectors([1.0, 0.0], [0.0, 1.0]))
    with pytest.raises(EmbeddingError, match="floating point"):
        index.upsert(chunk, np.array([[1, 0]], dtype=np.int64))  # type: ignore[arg-type]
    with pytest.raises(DimensionMismatchError):
        index.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), 1)
    with pytest.raises(ValueError, match="k must be positive"):
        index.search(np.array([1.0, 0.0], dtype=np.float32), 0)
    assert index.count() == 3


def test_zero_vectors_and_empty_index_are_handled() -> None:
    index = NumpyDenseIndex(2)
    query = np.array([1.0, 0.0], dtype=np.float32)
    assert index.search(query, 5) == []
    index.upsert([make_chunk("zero", "zero")], vectors([0.0, 0.0]))
    assert index.search(query, 5) == [("zero", 0.0)]


def test_filters_and_capacity_limit() -> None:
    index = NumpyDenseIndex(2, max_vectors=2)
    index.upsert(
        [
            make_chunk("a", "a", document_id="d1", metadata={"lang": "en"}),
            make_chunk("b", "b", document_id="d2", metadata={"lang": "de"}),
        ],
        vectors([1.0, 0.0], [1.0, 0.1]),
    )
    query = np.array([1.0, 0.0], dtype=np.float32)
    assert [cid for cid, _ in index.search(query, 5, {"lang": "de"})] == ["b"]
    assert index.search(query, 5, {"lang": "fr"}) == []
    with pytest.raises(LimitExceededError, match="limited to 2 vectors"):
        index.upsert([make_chunk("c", "c")], vectors([0.0, 1.0]))
    index.upsert([make_chunk("a", "a")], vectors([0.0, 1.0]))  # replacing is still allowed
    assert index.count() == 2


def test_growth_keeps_existing_rows() -> None:
    index = NumpyDenseIndex(4)
    rng = np.random.default_rng(7)
    matrix = rng.normal(size=(300, 4)).astype(np.float32)
    for start in range(0, 300, 50):
        index.upsert(
            [make_chunk(f"c{i:03d}", "t") for i in range(start, start + 50)],
            matrix[start : start + 50],
        )
    best = index.search(matrix[17], 1)
    assert best[0][0] == "c017"
    assert best[0][1] == pytest.approx(1.0, abs=1e-5)


# --------------------------------------------------------------------------- embedders


def test_hashing_embedder_is_deterministic_normalized_and_lexical() -> None:
    embedder = HashingEmbedder(64)
    matrix = embedder.embed_documents(
        ["gateway retry policy", "gateway retry policy", "invoice pdf export", ""]
    )
    assert matrix.shape == (4, 64)
    assert matrix.dtype == np.float32
    assert np.array_equal(matrix[0], matrix[1])
    assert np.linalg.norm(matrix[0]) == pytest.approx(1.0, abs=1e-6)
    assert not matrix[3].any()  # empty text -> zero vector, not NaN
    query = embedder.embed_query("retry policies")
    assert float(matrix[0] @ query) > float(matrix[2] @ query)
    assert embedder.identity.kind == "test"
    with pytest.raises(ValueError, match="at least 8"):
        HashingEmbedder(4)


class _FakeSentenceTransformer:
    def __init__(self, dimension: int = 3, bad_shape: bool = False) -> None:
        self.dimension = dimension
        self.bad_shape = bad_shape
        self.seen: list[tuple[list[str], dict[str, object]]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:  # type: ignore[type-arg]
        self.seen.append((texts, kwargs))
        width = self.dimension + 1 if self.bad_shape else self.dimension
        return np.ones((len(texts), width), dtype=np.float64)


def test_sentence_transformer_adapter_loads_lazily_and_passes_settings() -> None:
    loads: list[tuple[str, str | None, int]] = []
    model = _FakeSentenceTransformer()

    def factory(name: str, revision: str | None, threads: int) -> _FakeSentenceTransformer:
        loads.append((name, revision, threads))
        return model

    embedder = SentenceTransformerEmbedder(
        "org/model",
        revision="abc123",
        batch_size=8,
        threads=2,
        query_prefix="query: ",
        document_prefix="passage: ",
        model_factory=factory,
    )
    assert loads == []  # nothing is loaded at construction time
    assert embedder.identity.dimension == 3
    assert embedder.identity.key == "org/model@abc123:3"
    assert embedder.identity.kind == "neural"
    matrix = embedder.embed_documents(["a", "b"])
    vector = embedder.embed_query("q")
    assert matrix.shape == (2, 3)
    assert matrix.dtype == np.float32
    assert vector.shape == (3,)
    assert loads == [("org/model", "abc123", 2)]
    assert model.seen[0][0] == ["passage: a", "passage: b"]
    assert model.seen[1][0] == ["query: q"]
    assert model.seen[0][1]["batch_size"] == 8
    assert model.seen[0][1]["normalize_embeddings"] is True
    assert embedder.embed_documents([]).shape == (0, 3)
    embedder.close()


def test_sentence_transformer_adapter_rejects_wrong_shapes() -> None:
    embedder = SentenceTransformerEmbedder(
        "org/model", model_factory=lambda *_: _FakeSentenceTransformer(bad_shape=True)
    )
    with pytest.raises(EmbeddingError, match="returned shape"):
        embedder.embed_documents(["a"])


def test_missing_embeddings_extra_gives_an_actionable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    real_import = builtins.__import__

    def blocked(name: str, *args: object, **kwargs: object) -> object:
        if name in {"torch", "sentence_transformers"}:
            raise ImportError(name)
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", blocked)
    from ragforge.contracts.errors import MissingExtraError

    with pytest.raises(MissingExtraError, match=r'pip install "ragforge-amir\[embeddings\]"'):
        SentenceTransformerEmbedder("org/model").embed_query("x")


def test_query_cache_hits_evicts_and_can_be_cleared() -> None:
    inner = HashingEmbedder(16)
    calls: list[str] = []
    original = inner.embed_query

    def counting(text: str) -> np.ndarray:  # type: ignore[type-arg]
        calls.append(text)
        return original(text)

    inner.embed_query = counting  # type: ignore[method-assign]
    cached = CachedEmbedder(inner, max_entries=2)
    first = cached.embed_query("a")
    assert cached.embed_query("a") is first
    cached.embed_query("b")
    cached.embed_query("c")  # evicts "a" (least recently used)
    cached.embed_query("a")
    assert calls == ["a", "b", "c", "a"]
    assert (cached.hits, cached.misses) == (1, 4)
    with pytest.raises(ValueError, match="read-only"):
        first[0] = 1.0  # cached vectors cannot be mutated by callers
    cached.clear()
    cached.embed_query("a")
    assert len(calls) == 5
    disabled = CachedEmbedder(inner, max_entries=0)
    disabled.embed_query("z")
    disabled.embed_query("z")
    assert calls[-2:] == ["z", "z"]
