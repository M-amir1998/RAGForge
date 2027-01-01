"""Qdrant backend against the real client in embedded local mode (no server)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("qdrant_client")

from ragforge import PipelineConfig, RAGPipeline
from ragforge.contracts.errors import IndexStateError
from ragforge.indexing.qdrant import QdrantDenseIndex, make_client
from tests.helpers import make_chunk

QUESTION = "How often is a full backup of the Ledger database taken?"


def test_collection_dimension_mismatch_is_detected(tmp_path: Path) -> None:
    client = make_client(path=str(tmp_path / "q"))
    first = QdrantDenseIndex(client, "chunks", 4)
    first.upsert([make_chunk("a", "a")], np.ones((1, 4), dtype=np.float32))
    assert first.count() == 1
    with pytest.raises(IndexStateError, match="4-dimensional vectors"):
        QdrantDenseIndex(client, "chunks", 8)
    first.close()


def test_vectors_persist_in_local_mode(tmp_path: Path) -> None:
    location = str(tmp_path / "q")
    index = QdrantDenseIndex(make_client(path=location), "chunks", 2)
    index.upsert(
        [make_chunk("x", "x"), make_chunk("y", "y")],
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    index.close()
    reopened = QdrantDenseIndex(make_client(path=location), "chunks", 2)
    assert reopened.count() == 2
    hits = reopened.search(np.array([0.9, 0.1], dtype=np.float32), 2)
    assert [chunk_id for chunk_id, _ in hits] == ["x", "y"]
    reopened.close()


def test_pipeline_with_qdrant_matches_the_numpy_backend(
    make_config: Callable[..., PipelineConfig], demo_root: Path, tmp_path: Path
) -> None:
    reference_config = make_config()
    with RAGPipeline.from_config(reference_config) as reference:
        reference.ingest([demo_root / "documents"])
        expected_dense = reference.retrieve(QUESTION, retriever="dense").chunk_ids
        expected_answer = reference.ask(QUESTION).answer

    config = make_config(
        index={
            "path": str(tmp_path / "qdrant-index"),
            "dense_backend": "qdrant",
            "qdrant": {"path": str(tmp_path / "qdrant-data"), "collection": "demo"},
        }
    )
    with RAGPipeline.from_config(config) as pipeline:
        pipeline.ingest([demo_root / "documents"])
        assert pipeline.manifest.dense_backend == "qdrant"
        assert pipeline.toolbox.index.dense.count() == pipeline.manifest.chunk_count
        assert pipeline.retrieve(QUESTION, retriever="dense").chunk_ids == expected_dense
        assert pipeline.ask(QUESTION).answer == expected_answer
        filtered = pipeline.retrieve(
            "retry policy", retriever="dense", filters={"source": "documents/gateway.md"}
        )
        assert {hit.chunk.source for hit in filtered.hits} == {"documents/gateway.md"}

    with RAGPipeline.open(config) as reopened:  # vectors come back from Qdrant's own storage
        assert reopened.toolbox.index.dense.count() == reopened.manifest.chunk_count
        assert reopened.retrieve(QUESTION, retriever="dense").chunk_ids == expected_dense
        teams = next(
            v.document_id
            for v in reopened.corpus_manifest().documents
            if v.source.endswith("teams.md")
        )
        removed = reopened.delete([teams]).chunks_removed
        assert removed > 0
        assert reopened.toolbox.index.dense.count() == reopened.manifest.chunk_count


def test_missing_vectors_in_qdrant_are_restored_from_the_store(
    make_config: Callable[..., PipelineConfig], demo_root: Path, tmp_path: Path
) -> None:
    config = make_config(
        index={
            "path": str(tmp_path / "idx"),
            "dense_backend": "qdrant",
            "qdrant": {"path": str(tmp_path / "qdata")},
        }
    )
    with RAGPipeline.from_config(config) as pipeline:
        pipeline.ingest([demo_root / "documents"])
        total = pipeline.manifest.chunk_count
        some = list(pipeline.retrieve("gateway", retriever="dense", k=5).chunk_ids)
        pipeline.toolbox.index.dense.delete(some)  # simulate Qdrant falling behind the store
        assert pipeline.toolbox.index.dense.count() == total - len(some)
    with RAGPipeline.open(config) as reopened:
        assert reopened.toolbox.index.dense.count() == total
