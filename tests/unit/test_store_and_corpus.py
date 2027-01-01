from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from ragforge.chunking import RecursiveChunker
from ragforge.contracts.errors import (
    EmbeddingError,
    IndexCompatibilityError,
    IndexStateError,
)
from ragforge.contracts.models import Document, DocumentVersion
from ragforge.embedding import HashingEmbedder
from ragforge.indexing import BM25Index, CorpusIndex, NumpyDenseIndex, SQLiteStore
from ragforge.text import RegexTokenizer, normalize_text
from tests.helpers import make_chunk


def version(document_id: str, digest: str = "h1", chunks: int = 1) -> DocumentVersion:
    return DocumentVersion(
        document_id=document_id,
        content_hash=digest,
        source=f"{document_id}.md",
        ingested_at="2026-01-01T00:00:00+00:00",
        chunk_count=chunks,
    )


def unit(rows: int, dimension: int = 4) -> np.ndarray:  # type: ignore[type-arg]
    return np.tile(np.arange(1, dimension + 1, dtype=np.float32), (rows, 1))


def document(name: str, text: str) -> Document:
    return Document(document_id=name, text=normalize_text(text), source=f"{name}.md")


def open_index(directory: Path, *, dimension: int = 32, chunk_tokens: int = 12, **kwargs: int):
    embedder = HashingEmbedder(dimension)
    return CorpusIndex(
        directory,
        store=SQLiteStore(directory, create=True),
        embedder=embedder,
        chunker=RecursiveChunker(RegexTokenizer(), chunk_tokens, 0),
        sparse=BM25Index(),
        dense=NumpyDenseIndex(dimension),
        **kwargs,
    )


# --------------------------------------------------------------------------- store


def test_store_round_trips_chunks_and_vectors(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path, create=True)
    chunks = [
        make_chunk("d:1", "first", document_id="d", ordinal=0, section_id="s"),
        make_chunk("d:2", "second", document_id="d", ordinal=1, start=10, section_id="s"),
    ]
    assert store.replace_document(version("d", chunks=2), chunks, unit(2)) == []
    assert store.get_chunks(["d:2", "missing", "d:1"]) == [chunks[1], chunks[0]]
    assert store.get_document_chunks("d") == chunks
    assert store.get_section_chunks("s") == chunks
    assert store.counts() == (1, 2)
    batches = list(store.iter_chunks_with_vectors(4, batch_size=1))
    assert [batch[0][0].chunk_id for batch in batches] == ["d:1", "d:2"]
    assert np.array_equal(batches[0][1], unit(1))
    assert store.integrity_problems() == []
    store.close()


def test_replace_removes_stale_chunks_and_delete_cascades(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path, create=True)
    store.replace_document(
        version("d", "h1", 2),
        [
            make_chunk("d:1", "a", document_id="d"),
            make_chunk("d:2", "b", document_id="d", ordinal=1),
        ],
        unit(2),
    )
    stale = store.replace_document(
        version("d", "h2", 1), [make_chunk("d:3", "c", document_id="d")], unit(1)
    )
    assert stale == ["d:1", "d:2"]
    assert store.get_chunks(["d:1", "d:2", "d:3"]) == [make_chunk("d:3", "c", document_id="d")]
    assert [len(batch[0]) for batch in store.iter_chunks_with_vectors(4)] == [1]
    assert store.delete_document("d") == ["d:3"]
    assert store.counts() == (0, 0)
    assert list(store.iter_chunks_with_vectors(4)) == []
    assert store.delete_document("d") == []
    store.close()


def test_failed_write_rolls_back_completely(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path, create=True)
    store.replace_document(version("d"), [make_chunk("d:1", "kept", document_id="d")], unit(1))
    duplicate_ids = [
        make_chunk("d:9", "x", document_id="d"),
        make_chunk("d:9", "y", document_id="d", ordinal=1),
    ]
    with pytest.raises(sqlite3.IntegrityError):
        store.replace_document(version("d", "h2", 2), duplicate_ids, unit(2))
    # The previous version is still fully there.
    assert store.get_document_version("d") == version("d")
    assert [chunk.chunk_id for chunk in store.get_document_chunks("d")] == ["d:1"]
    assert store.integrity_problems() == []
    with pytest.raises(ValueError, match="one vector is required per chunk"):
        store.replace_document(version("e"), [make_chunk("e:1", "x", document_id="e")], unit(2))
    store.close()


def test_store_persists_across_connections_and_detects_problems(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path, create=True)
    store.replace_document(version("d"), [make_chunk("d:1", "kept", document_id="d")], unit(1))
    before = store.content_version()
    store.close()

    reopened = SQLiteStore(tmp_path, create=False)
    assert reopened.content_version() == before
    assert reopened.find_by_content_hash("h1", exclude="other") == "d"
    assert reopened.find_by_content_hash("h1", exclude="d") is None
    with pytest.raises(IndexStateError, match="4 dimensions, expected 8"):
        list(reopened.iter_chunks_with_vectors(8))
    reopened.close()


def test_missing_and_corrupt_stores_raise_typed_errors(tmp_path: Path) -> None:
    with pytest.raises(IndexStateError, match="no index found"):
        SQLiteStore(tmp_path / "absent", create=False)
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "store.sqlite3").write_bytes(b"this is not a sqlite database at all" * 10)
    with pytest.raises(IndexStateError, match="unreadable"):
        SQLiteStore(broken, create=False)


def test_unsupported_store_schema_is_refused(tmp_path: Path) -> None:
    SQLiteStore(tmp_path, create=True).close()
    connection = sqlite3.connect(tmp_path / "store.sqlite3")
    connection.execute("UPDATE meta SET value = '99' WHERE key = 'store_schema'")
    connection.commit()
    connection.close()
    with pytest.raises(IndexStateError, match="schema 99 is not supported"):
        SQLiteStore(tmp_path, create=False)


# --------------------------------------------------------------------------- corpus index


def test_ingest_is_idempotent_and_updates_replace_stale_chunks(tmp_path: Path) -> None:
    index = open_index(tmp_path)
    first = index.upsert_documents(
        [document("a", "The gateway retries three times."), document("b", "Backups run nightly.")]
    )
    assert (first.added, first.chunks_written) == (("a", "b"), 2)
    version_one = index.manifest.content_version

    again = index.upsert_documents([document("a", "The gateway retries three times.")])
    assert again.unchanged == ("a",)
    assert again.chunks_written == 0
    assert index.manifest.content_version == version_one

    changed = index.upsert_documents([document("a", "The gateway retries five times now.")])
    assert changed.updated == ("a",)
    assert (changed.chunks_written, changed.chunks_removed) == (1, 1)
    assert index.manifest.content_version != version_one
    assert index.manifest.chunk_count == 2
    assert index.sparse.search("three", 5) == []  # stale chunk left both indexes
    assert len(index.sparse.search("five", 5)) == 1
    assert index.dense.count() == 2
    index.close()


def test_delete_removes_everything_and_reports_unknown_ids(tmp_path: Path) -> None:
    index = open_index(tmp_path)
    index.upsert_documents([document("a", "gateway retries"), document("b", "ledger backups")])
    report = index.delete_documents(["a", "nope"])
    assert report.deleted == ("a",)
    assert [failure.source for failure in report.failures] == ["nope"]
    assert index.manifest.document_count == 1
    assert index.sparse.search("gateway", 5) == []
    assert index.dense.count() == 1
    assert [v.document_id for v in index.corpus_manifest().documents] == ["b"]
    index.close()


def test_reopening_rebuilds_indexes_without_embedding_again(tmp_path: Path) -> None:
    index = open_index(tmp_path)
    index.upsert_documents([document("a", "The gateway retries three times.")])
    expected = index.sparse.search("gateway", 5)
    manifest = index.manifest
    index.close()

    calls: list[int] = []
    reopened = open_index(tmp_path)
    original = reopened.embedder.embed_documents
    reopened.embedder.embed_documents = lambda texts: calls.append(len(texts)) or original(texts)  # type: ignore[method-assign]
    assert reopened.manifest == manifest
    assert reopened.recovered is False
    assert reopened.sparse.search("gateway", 5) == expected
    assert reopened.dense.count() == 1
    assert calls == []
    reopened.close()


def test_incompatible_embedding_or_chunking_is_refused_on_open(tmp_path: Path) -> None:
    index = open_index(tmp_path)
    index.upsert_documents([document("a", "gateway retries")])
    index.close()
    with pytest.raises(IndexCompatibilityError, match="different embedding model"):
        open_index(tmp_path, dimension=64)
    with pytest.raises(IndexCompatibilityError, match="different chunking settings"):
        open_index(tmp_path, chunk_tokens=40)


def test_stale_manifest_after_interrupted_write_is_recomputed(tmp_path: Path) -> None:
    index = open_index(tmp_path)
    index.upsert_documents([document("a", "gateway retries")])
    # Simulate a crash after the document commit but before the manifest update.
    index.store.replace_document(
        version("b"), [make_chunk("b:1", "ledger backups", document_id="b")], unit(1, 32)
    )
    index.close()

    reopened = open_index(tmp_path)
    assert reopened.recovered is True
    assert reopened.manifest.document_count == 2
    assert reopened.manifest.chunk_count == 2
    assert len(reopened.sparse.search("ledger", 5)) == 1
    assert (tmp_path / "manifest.json").read_text(encoding="utf-8").count('"chunk_count": 2') == 1
    reopened.close()


def test_failures_are_reported_per_document_and_do_not_stop_the_batch(tmp_path: Path) -> None:
    index = open_index(tmp_path, max_documents=2)
    report = index.upsert_documents(
        [
            document("a", "gateway retries"),
            document("empty", "   "),
            document("a", "duplicate id in the same batch"),
            document("b", "ledger backups"),
            document("c", "one document too many"),
        ]
    )
    assert report.added == ("a", "b")
    assert [(f.source, f.error_type) for f in report.failures] == [
        ("empty.md", "IngestionError"),
        ("a.md", "IngestionError"),
        ("c.md", "LimitExceededError"),
    ]
    assert not report.ok
    assert index.manifest.document_count == 2
    index.close()


def test_chunk_limit_and_duplicate_content_reporting(tmp_path: Path) -> None:
    index = open_index(tmp_path, max_chunks=2)
    report = index.upsert_documents(
        [document("a", "same content here"), document("b", "same content here")]
    )
    assert report.duplicate_content == {"b": "a"}
    over = index.upsert_documents([document("c", "a third chunk")])
    assert [f.error_type for f in over.failures] == ["LimitExceededError"]
    index.close()


def test_bad_embeddings_never_reach_the_store(tmp_path: Path) -> None:
    index = open_index(tmp_path)
    index.embedder.embed_documents = lambda texts: np.full((len(texts), 32), np.nan, np.float32)  # type: ignore[method-assign]
    report = index.upsert_documents([document("a", "gateway retries")])
    assert [f.error_type for f in report.failures] == [EmbeddingError.__name__]
    assert index.store.counts() == (0, 0)
    assert index.dense.count() == 0
    index.close()


def test_rebuild_restores_search_indexes_from_the_store(tmp_path: Path) -> None:
    index = open_index(tmp_path)
    index.upsert_documents([document("a", "gateway retries"), document("b", "ledger backups")])
    index.sparse.delete([chunk_id for chunk_id, _ in index.sparse.search("gateway", 5)])
    assert index.sparse.search("gateway", 5) == []
    index.rebuild()
    assert len(index.sparse.search("gateway", 5)) == 1
    index.close()
