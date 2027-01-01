"""Contract tests: every implementation of a protocol must pass the same checks.

To cover a new backend, add a factory to the relevant ``*_FACTORIES`` mapping.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ragforge.contracts.errors import DimensionMismatchError, EmbeddingError, ProviderError
from ragforge.contracts.generation import GenerationPurpose, GenerationRequest, GenerationResponse
from ragforge.contracts.models import RetrievalScore, RetrievedChunk, ScoreKind
from ragforge.contracts.protocols import (
    DenseIndex,
    Embedder,
    Generator,
    Reranker,
    Retriever,
    SparseIndex,
)
from ragforge.embedding import CachedEmbedder, HashingEmbedder, SentenceTransformerEmbedder
from ragforge.generation import (
    ExtractiveGenerator,
    OllamaGenerator,
    OpenAICompatibleGenerator,
    ReplayGenerator,
    TransformersGenerator,
)
from ragforge.indexing import BM25Index, NumpyDenseIndex
from ragforge.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from ragforge.retrieval.rerank import CrossEncoderReranker, LexicalReranker, MMRReranker
from tests.helpers import AxisEmbedder, FakeTransport, make_chunk

CHUNKS = [
    make_chunk("c1", "gateway retry policy", document_id="d1", metadata={"team": "orion"}),
    make_chunk("c2", "ledger backup policy", document_id="d2", metadata={"team": "lyra"}),
    make_chunk("c3", "scheduler lease renewal", document_id="d3", metadata={"team": "vega"}),
]
KEYWORDS = ["gateway", "ledger", "scheduler", "policy"]


class _Lookup:
    def get_chunks(self, chunk_ids: list[str]) -> list[Any]:
        by_id = {chunk.chunk_id: chunk for chunk in CHUNKS}
        return [by_id[chunk_id] for chunk_id in chunk_ids if chunk_id in by_id]

    def get_document_chunks(self, document_id: str) -> list[Any]:
        return [chunk for chunk in CHUNKS if chunk.document_id == document_id]


# --------------------------------------------------------------------------- sparse indexes

SPARSE_FACTORIES: dict[str, Callable[[], SparseIndex]] = {"bm25": BM25Index}


@pytest.fixture(params=sorted(SPARSE_FACTORIES))
def sparse(request: pytest.FixtureRequest) -> SparseIndex:
    index = SPARSE_FACTORIES[request.param]()
    index.upsert(CHUNKS)
    return index


def test_sparse_crud_and_query_semantics(sparse: SparseIndex) -> None:
    assert isinstance(sparse, SparseIndex)
    assert sparse.count() == 3
    results = sparse.search("policy", 10)
    assert {chunk_id for chunk_id, _ in results} == {"c1", "c2"}
    assert all(score > 0 for _, score in results)
    assert [score for _, score in results] == sorted((s for _, s in results), reverse=True)
    assert len(sparse.search("policy", 1)) == 1
    assert sparse.search("nothing-matches-this", 5) == []
    assert [cid for cid, _ in sparse.search("policy", 5, {"team": "lyra"})] == ["c2"]
    sparse.upsert([make_chunk("c1", "entirely new words")])
    assert sparse.count() == 3
    assert {cid for cid, _ in sparse.search("policy", 10)} == {"c2"}
    sparse.delete(["c2", "never-existed"])
    assert sparse.count() == 2
    assert sparse.search("policy", 10) == []
    with pytest.raises(ValueError, match="positive"):
        sparse.search("policy", 0)


# --------------------------------------------------------------------------- dense indexes


def _qdrant(_: Path) -> DenseIndex:
    pytest.importorskip("qdrant_client")
    from ragforge.indexing.qdrant import QdrantDenseIndex, make_client

    return QdrantDenseIndex(make_client(), "contract", len(KEYWORDS))  # in-memory local mode


DENSE_FACTORIES: dict[str, Callable[[Path], DenseIndex]] = {
    "numpy": lambda _: NumpyDenseIndex(len(KEYWORDS)),
    "qdrant(local mode)": _qdrant,
}


@pytest.fixture(params=sorted(DENSE_FACTORIES))
def dense(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    index = DENSE_FACTORIES[request.param](tmp_path)
    index.upsert(CHUNKS, AxisEmbedder(KEYWORDS).embed_documents([c.text for c in CHUNKS]))
    yield index
    index.close()


def test_dense_crud_query_and_filter_semantics(dense: DenseIndex) -> None:
    assert isinstance(dense, DenseIndex)
    embedder = AxisEmbedder(KEYWORDS)
    assert dense.dimension == len(KEYWORDS)
    assert dense.count() == 3
    results = dense.search(embedder.embed_query("gateway policy"), 3)
    assert [chunk_id for chunk_id, _ in results] == ["c1", "c2", "c3"]
    assert results[0][1] == pytest.approx(1.0, abs=1e-5)
    assert results[2][1] == pytest.approx(0.0, abs=1e-5)
    assert len(dense.search(embedder.embed_query("gateway"), 1)) == 1
    filtered = dense.search(embedder.embed_query("gateway policy"), 3, {"team": "lyra"})
    assert [chunk_id for chunk_id, _ in filtered] == ["c2"]
    assert dense.search(embedder.embed_query("gateway"), 3, {"document_id": "nope"}) == []

    dense.upsert([CHUNKS[2]], embedder.embed_documents(["gateway gateway"]))
    assert dense.count() == 3
    assert dense.search(embedder.embed_query("gateway"), 1)[0][0] == "c3"
    dense.delete(["c3", "never-existed"])
    assert dense.count() == 2
    assert "c3" not in [cid for cid, _ in dense.search(embedder.embed_query("gateway"), 5)]


def test_dense_rejects_bad_vectors_and_stays_unchanged(dense: DenseIndex) -> None:
    extra = [make_chunk("c9", "extra")]
    with pytest.raises(DimensionMismatchError):
        dense.upsert(extra, np.ones((1, len(KEYWORDS) + 1), dtype=np.float32))
    with pytest.raises(EmbeddingError):
        dense.upsert(extra, np.full((1, len(KEYWORDS)), np.nan, dtype=np.float32))
    with pytest.raises(ValueError, match="positive"):
        dense.search(np.ones(len(KEYWORDS), dtype=np.float32), 0)
    assert dense.count() == 3


# --------------------------------------------------------------------------- embedders


class _StubModel:
    def get_sentence_embedding_dimension(self) -> int:
        return 6

    def encode(self, texts: list[str], **kwargs: Any) -> Any:
        rows = [[float(len(text) % 5 + 1)] * 6 for text in texts]
        matrix = np.array(rows, dtype=np.float32)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


EMBEDDER_FACTORIES: dict[str, Callable[[], Embedder]] = {
    "hashing": lambda: HashingEmbedder(48),
    "sentence-transformers(stub model)": lambda: SentenceTransformerEmbedder(
        "stub/model", model_factory=lambda *_: _StubModel()
    ),
    "cached(hashing)": lambda: CachedEmbedder(HashingEmbedder(48), 8),
}


@pytest.mark.parametrize("name", sorted(EMBEDDER_FACTORIES))
def test_embedder_contract(name: str) -> None:
    embedder = EMBEDDER_FACTORIES[name]()
    assert isinstance(embedder, Embedder)
    texts = ["gateway retry policy", "Übergabe 重试", "third text"]
    matrix = embedder.embed_documents(texts)
    dimension = embedder.identity.dimension
    assert matrix.shape == (3, dimension)
    assert matrix.dtype == np.float32
    assert np.isfinite(matrix).all()
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(matrix, embedder.embed_documents(texts))  # deterministic
    query = embedder.embed_query("gateway retry policy")
    assert query.shape == (dimension,)
    assert embedder.embed_documents([]).shape == (0, dimension)
    assert embedder.identity.kind in {"test", "neural"}
    embedder.close()


# --------------------------------------------------------------------------- generators

_REQUEST = GenerationRequest(
    purpose=GenerationPurpose.ANSWER, system="system", prompt="prompt", question="question"
)


def _replay(tmp_path: Path) -> Generator:
    path = tmp_path / "rec.jsonl"
    key = _REQUEST.key("recorded-model")
    path.write_text(f'{{"key": "{key}", "text": "recorded"}}\n', encoding="utf-8")
    return ReplayGenerator(path, model="recorded-model")


class _Ids(list):  # type: ignore[type-arg]
    shape = (1, 4)


class _Tok:
    def apply_chat_template(self, messages: Any, **kwargs: Any) -> _Ids:
        return _Ids([1, 2, 3, 4])

    def decode(self, tokens: Any, skip_special_tokens: bool) -> str:
        return "local text"


class _Lm:
    def generate(self, input_ids: Any, **kwargs: Any) -> list[list[int]]:
        return [[1, 2, 3, 4, 5, 6]]


GENERATOR_FACTORIES: dict[str, Callable[[Path], Generator]] = {
    "extractive": lambda _: ExtractiveGenerator(),
    "ollama(fake transport)": lambda _: OllamaGenerator(
        "m", transport=FakeTransport([{"message": {"content": "ok"}}])
    ),
    "openai-compatible(fake transport)": lambda _: OpenAICompatibleGenerator(
        "m",
        base_url="http://127.0.0.1/v1",
        transport=FakeTransport([{"choices": [{"message": {"content": "ok"}}]}]),
    ),
    "transformers(fake model)": lambda _: TransformersGenerator(
        "m", loader=lambda *_: (_Tok(), _Lm())
    ),
    "replay": _replay,
}


@pytest.mark.parametrize("name", sorted(GENERATOR_FACTORIES))
def test_generator_contract(name: str, tmp_path: Path) -> None:
    generator = GENERATOR_FACTORIES[name](tmp_path)
    assert isinstance(generator, Generator)
    assert generator.identity.kind in {"test", "local", "hosted", "replay"}
    assert generator.identity.model
    assert generator.context_window > 0
    response = generator.generate(_REQUEST)
    assert isinstance(response, GenerationResponse)
    assert isinstance(response.text, str)
    assert response.text == response.text.strip()
    for count in (response.prompt_tokens, response.completion_tokens):
        assert count is None or count >= 0
    generator.close()
    generator.close()  # closing twice is harmless


@pytest.mark.parametrize(
    "factory",
    [
        lambda: OllamaGenerator("m", transport=FakeTransport([ProviderError("down")])),
        lambda: OpenAICompatibleGenerator(
            "m", base_url="http://127.0.0.1/v1", transport=FakeTransport([ProviderError("down")])
        ),
        lambda: OllamaGenerator("m", transport=FakeTransport([{"unexpected": True}])),
    ],
)
def test_generators_fail_with_typed_provider_errors(factory: Callable[[], Generator]) -> None:
    with pytest.raises(ProviderError):
        factory().generate(_REQUEST)


# --------------------------------------------------------------------------- retrievers


def _retrievers() -> dict[str, Retriever]:
    sparse_index = BM25Index()
    sparse_index.upsert(CHUNKS)
    embedder = AxisEmbedder(KEYWORDS)
    dense_index = NumpyDenseIndex(len(KEYWORDS))
    dense_index.upsert(CHUNKS, embedder.embed_documents([c.text for c in CHUNKS]))
    lookup = _Lookup()
    bm25 = BM25Retriever(sparse_index, lookup)  # type: ignore[arg-type]
    dense = DenseRetriever(dense_index, embedder, lookup)  # type: ignore[arg-type]
    return {"bm25": bm25, "dense": dense, "hybrid": HybridRetriever(bm25, dense)}


@pytest.mark.parametrize("name", ["bm25", "dense", "hybrid"])
def test_retriever_contract(name: str) -> None:
    retriever = _retrievers()[name]
    assert isinstance(retriever, Retriever)
    result = retriever.retrieve("gateway policy", 2)
    assert result.retriever == name
    assert result.query == "gateway policy"
    assert 0 < len(result.hits) <= 2
    assert [hit.rank for hit in result.hits] == list(range(1, len(result.hits) + 1))
    assert result.hits[0].chunk.chunk_id == "c1"
    assert len(set(result.chunk_ids)) == len(result.chunk_ids)
    assert result.document_ids[0] == "d1"
    assert retriever.retrieve("   ", 3).hits == ()
    filtered = retriever.retrieve("policy", 3, {"team": "lyra"})
    assert [hit.chunk.chunk_id for hit in filtered.hits] == ["c2"]
    with pytest.raises(ValueError, match="positive"):
        retriever.retrieve("gateway", 0)


# --------------------------------------------------------------------------- rerankers


class _Scores:
    def predict(self, pairs: list[tuple[str, str]], **kwargs: Any) -> list[float]:
        return [float(len(text)) for _, text in pairs]


RERANKER_FACTORIES: dict[str, Callable[[], Reranker]] = {
    "lexical": LexicalReranker,
    "mmr": lambda: MMRReranker(0.5),
    "cross-encoder(stub model)": lambda: CrossEncoderReranker(
        "stub", model_factory=lambda *_: _Scores()
    ),
}


@pytest.mark.parametrize("name", sorted(RERANKER_FACTORIES))
def test_reranker_contract(name: str) -> None:
    reranker = RERANKER_FACTORIES[name]()
    assert isinstance(reranker, Reranker)
    hits = [
        RetrievedChunk(
            chunk=chunk,
            score=RetrievalScore(value=1.0 / rank, kind=ScoreKind.RRF),
            rank=rank,
            retriever="hybrid",
        )
        for rank, chunk in enumerate([*CHUNKS, CHUNKS[0]], start=1)
    ]
    ranked = reranker.rerank("gateway policy", hits, 2)
    assert len(ranked) == 2
    assert [hit.rank for hit in ranked] == [1, 2]
    ids = [hit.chunk.chunk_id for hit in ranked]
    assert len(set(ids)) == 2  # no duplicates
    assert set(ids) <= {chunk.chunk_id for chunk in CHUNKS}  # never invents chunks
    assert len(reranker.rerank("gateway policy", hits, 10)) == 3
    assert reranker.rerank("gateway policy", [], 3) == []
    with pytest.raises(ValueError, match="positive"):
        reranker.rerank("gateway policy", hits, 0)
