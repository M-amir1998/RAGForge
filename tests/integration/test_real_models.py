"""Opt-in tests that load real checkpoints (``pytest -m real_model``).

They download about 180 MB on first use and need the ``embeddings`` extra, so
they are excluded from the default suite and from ``scripts/ci.py all``.
Revisions are pinned to the ones used in the committed benchmarks.
"""

from __future__ import annotations

import numpy as np
import pytest

from ragforge.embedding import SentenceTransformerEmbedder
from ragforge.retrieval.rerank import CrossEncoderReranker
from tests.helpers import make_chunk

pytestmark = [pytest.mark.real_model, pytest.mark.network]

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def test_minilm_embeddings_capture_paraphrase() -> None:
    pytest.importorskip("sentence_transformers")
    embedder = SentenceTransformerEmbedder(
        EMBEDDING_MODEL, revision=EMBEDDING_REVISION, batch_size=8, threads=2
    )
    assert embedder.identity.dimension == 384
    assert embedder.identity.kind == "neural"
    documents = embedder.embed_documents(
        [
            "The gateway retries a failed upstream request up to three times.",
            "Backups of the ledger database are retained for 35 days.",
        ]
    )
    assert documents.shape == (2, 384)
    assert np.allclose(np.linalg.norm(documents, axis=1), 1.0, atol=1e-4)
    # No content word in common with the first document, same meaning.
    query = embedder.embed_query("How many attempts does the entry point make before giving up?")
    scores = documents @ query
    assert scores[0] > scores[1]
    embedder.close()


def test_cross_encoder_ranks_the_answering_passage_first() -> None:
    pytest.importorskip("sentence_transformers")
    from ragforge.contracts.models import RetrievalScore, RetrievedChunk, ScoreKind

    texts = [
        "Invoices are exported as PDF files every night.",
        "The gateway retries a failed upstream request up to three times.",
        "Team Orion maintains the gateway service.",
    ]
    hits = [
        RetrievedChunk(
            chunk=make_chunk(f"c{i}", text),
            score=RetrievalScore(value=1.0 / (i + 1), kind=ScoreKind.RRF),
            rank=i + 1,
            retriever="hybrid",
        )
        for i, text in enumerate(texts)
    ]
    reranker = CrossEncoderReranker(RERANKER_MODEL, revision=RERANKER_REVISION, threads=2)
    ranked = reranker.rerank("How often does the gateway retry a failed request?", hits, 3)
    assert ranked[0].chunk.chunk_id == "c1"
    assert [hit.rank for hit in ranked] == [1, 2, 3]
