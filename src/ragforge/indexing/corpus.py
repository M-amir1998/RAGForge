"""The corpus index: store + sparse index + dense index kept in step."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from ragforge._util import atomic_write_text, utc_now_iso
from ragforge._version import __version__
from ragforge.contracts.errors import (
    IndexCompatibilityError,
    IngestionError,
    LimitExceededError,
    RAGForgeError,
)
from ragforge.contracts.ids import content_hash
from ragforge.contracts.models import (
    Chunk,
    CorpusManifest,
    Document,
    DocumentVersion,
    IndexCapabilities,
    IndexManifest,
    IngestFailure,
    IngestReport,
)
from ragforge.contracts.protocols import Chunker, DenseIndex, Embedder, Matrix, SparseIndex
from ragforge.indexing.dense import validate_vectors
from ragforge.indexing.store import SQLiteStore, export_manifest

INDEX_SCHEMA_VERSION = 1
MANIFEST_FILENAME = "manifest.json"


#: Documents are embedded in groups of about this many model batches.
_GROUP_BATCHES = 4


@dataclass(frozen=True)
class _Prepared:
    """A chunked document waiting to be embedded and stored."""

    document: Document
    digest: str
    replaces: bool
    chunks: list[Chunk]


@dataclass
class _Outcome:
    """Accumulates the result of one ``upsert_documents`` call."""

    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    failures: list[IngestFailure] = field(default_factory=list)
    duplicates: dict[str, str] = field(default_factory=dict)
    written: int = 0
    removed: int = 0

    def fail(self, document: Document, error: Exception) -> None:
        self.failures.append(
            IngestFailure(
                source=document.source, error_type=type(error).__name__, message=str(error)
            )
        )


class IndexListener(Protocol):
    """Notified when chunks enter or leave the index (used by the evidence graph)."""

    def chunks_added(self, chunks: Sequence[Chunk]) -> None: ...

    def chunks_removed(self, chunk_ids: Sequence[str]) -> None: ...


class CorpusIndex:
    """Owns all index state for one directory and keeps it consistent.

    Writes go to the SQLite store first (atomically per document) and are then
    applied to the in-memory sparse/dense indexes. Opening an existing index
    rebuilds those in-memory indexes from the store, so no re-embedding is
    needed and derived state can never be stale after a restart.

    Not safe for concurrent writers; concurrent reads are fine once loaded.
    """

    def __init__(
        self,
        directory: Path,
        *,
        store: SQLiteStore,
        embedder: Embedder,
        chunker: Chunker,
        sparse: SparseIndex,
        dense: DenseIndex,
        dense_backend: str = "numpy",
        max_documents: int = 50_000,
        max_chunks: int = 250_000,
        embed_batch_size: int = 32,
        clock: Callable[[], str] = utc_now_iso,
    ) -> None:
        self.directory = directory
        self.store = store
        self.embedder = embedder
        self.chunker = chunker
        self.sparse = sparse
        self.dense = dense
        self.dense_backend = dense_backend
        self.max_documents = max_documents
        self.max_chunks = max_chunks
        self.embed_batch_size = embed_batch_size
        self._clock = clock
        self._listeners: list[IndexListener] = []
        self.recovered = False
        self._manifest = self._load_or_create_manifest()
        self._load_derived_state()

    # ------------------------------------------------------------------ manifest

    def _load_or_create_manifest(self) -> IndexManifest:
        stored = self.store.read_manifest()
        if stored is None:
            now = self._clock()
            manifest = self._build_manifest(created_at=now, updated_at=now)
            self._persist_manifest(manifest)
            return manifest
        self._check_compatible(stored)
        documents, chunks = self.store.counts()
        stale = (
            stored.document_count != documents
            or stored.chunk_count != chunks
            or stored.content_version != self.store.content_version()
        )
        if stale:
            # A crash between a document commit and the manifest update leaves
            # the manifest behind the (consistent) store. Recompute it.
            self.recovered = True
            manifest = self._build_manifest(created_at=stored.created_at, updated_at=self._clock())
            self._persist_manifest(manifest)
            return manifest
        return stored

    def _check_compatible(self, stored: IndexManifest) -> None:
        if stored.schema_version != INDEX_SCHEMA_VERSION:
            raise IndexCompatibilityError(
                f"index schema version {stored.schema_version} is not supported by this release "
                f"(expected {INDEX_SCHEMA_VERSION}); rebuild the index"
            )
        current = self.embedder.identity
        if stored.embedding != current:
            raise IndexCompatibilityError(
                "the index was built with a different embedding model: "
                f"stored {stored.embedding.key} ({stored.embedding.kind}), "
                f"configured {current.key} ({current.kind}). "
                "Use the original model or build a new index in another directory."
            )
        if stored.chunking != self.chunker.identity:
            raise IndexCompatibilityError(
                "the index was built with different chunking settings: "
                f"stored {stored.chunking.model_dump()}, "
                f"configured {self.chunker.identity.model_dump()}. "
                "Use the original settings or build a new index in another directory."
            )

    def _build_manifest(self, *, created_at: str, updated_at: str) -> IndexManifest:
        documents, chunks = self.store.counts()
        return IndexManifest(
            schema_version=INDEX_SCHEMA_VERSION,
            ragforge_version=__version__,
            created_at=created_at,
            updated_at=updated_at,
            embedding=self.embedder.identity,
            chunking=self.chunker.identity,
            document_count=documents,
            chunk_count=chunks,
            content_version=self.store.content_version(),
            dense_backend=self.dense_backend,
            capabilities=IndexCapabilities(),
        )

    def _persist_manifest(self, manifest: IndexManifest) -> None:
        self.store.write_manifest(manifest)
        atomic_write_text(self.directory / MANIFEST_FILENAME, export_manifest(manifest))

    def _refresh_manifest(self) -> None:
        self._manifest = self._build_manifest(
            created_at=self._manifest.created_at, updated_at=self._clock()
        )
        self._persist_manifest(self._manifest)

    @property
    def manifest(self) -> IndexManifest:
        return self._manifest

    def corpus_manifest(self) -> CorpusManifest:
        return CorpusManifest(
            content_version=self._manifest.content_version,
            documents=tuple(self.store.document_versions()),
        )

    # ------------------------------------------------------------------ derived state

    def add_listener(self, listener: IndexListener) -> None:
        """Register a listener and replay all existing chunks into it."""
        self._listeners.append(listener)
        for chunks, _ in self.store.iter_chunks_with_vectors(self.embedder.identity.dimension):
            listener.chunks_added(chunks)

    def _load_derived_state(self) -> None:
        problems = self.store.integrity_problems()
        if problems:
            raise IndexCompatibilityError(
                "index store failed its integrity check: " + "; ".join(problems)
            )
        dimension = self.embedder.identity.dimension
        external = self.dense.count() if self.dense_backend != "numpy" else 0
        _, stored_chunks = self.store.counts()
        reuse_external = self.dense_backend != "numpy" and external == stored_chunks
        for chunks, vectors in self.store.iter_chunks_with_vectors(dimension):
            self.sparse.upsert(chunks)
            if not reuse_external:
                self.dense.upsert(chunks, vectors)

    def rebuild(self) -> None:
        """Re-create sparse and dense indexes from the store (no re-embedding)."""
        dimension = self.embedder.identity.dimension
        for chunks, vectors in self.store.iter_chunks_with_vectors(dimension):
            self.sparse.upsert(chunks)
            self.dense.upsert(chunks, vectors)
        self._refresh_manifest()

    # ------------------------------------------------------------------ writes

    def upsert_documents(self, documents: Iterable[Document]) -> IngestReport:
        """Add or replace documents. Idempotent: unchanged content is a no-op.

        Every failure is reported per document; the rest of the batch still
        proceeds. Each document is committed atomically. Chunks of several
        documents are embedded together (``embed_batch_size`` chunks per model
        call), which matters with real models where per-call overhead is high.
        """
        started = time.perf_counter()
        outcome = _Outcome()
        seen: set[str] = set()
        documents_planned, chunks_planned = self.store.counts()
        group: list[_Prepared] = []
        group_chunks = 0

        for document in documents:
            try:
                if document.document_id in seen:
                    raise IngestionError("duplicate document id in this batch")
                seen.add(document.document_id)
                digest = content_hash(document.text)
                previous = self.store.get_document_version(document.document_id)
                if previous is not None and previous.content_hash == digest:
                    outcome.unchanged.append(document.document_id)
                    continue
                chunks = self.chunker.chunk(document)
                if not chunks:
                    raise IngestionError("document contains no text after normalization")
                old_chunks = previous.chunk_count if previous else 0
                if previous is None and documents_planned + 1 > self.max_documents:
                    raise LimitExceededError(f"index is limited to {self.max_documents} documents")
                if chunks_planned - old_chunks + len(chunks) > self.max_chunks:
                    raise LimitExceededError(f"index is limited to {self.max_chunks} chunks")
            except RAGForgeError as exc:
                outcome.fail(document, exc)
                continue
            documents_planned += 0 if previous else 1
            chunks_planned += len(chunks) - old_chunks
            group.append(_Prepared(document, digest, previous is not None, chunks))
            group_chunks += len(chunks)
            if group_chunks >= self.embed_batch_size * _GROUP_BATCHES:
                released = self._commit_group(group, outcome)
                documents_planned -= released[0]
                chunks_planned -= released[1]
                group, group_chunks = [], 0
        self._commit_group(group, outcome)

        if outcome.added or outcome.updated:
            self._refresh_manifest()
        return IngestReport(
            added=tuple(outcome.added),
            updated=tuple(outcome.updated),
            unchanged=tuple(outcome.unchanged),
            failures=tuple(outcome.failures),
            duplicate_content=outcome.duplicates,
            chunks_written=outcome.written,
            chunks_removed=outcome.removed,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def _commit_group(self, group: list[_Prepared], outcome: _Outcome) -> tuple[int, int]:
        """Embed and store a group of prepared documents.

        Returns how many new documents and chunks that had been counted
        against the limits failed after all, so the caller can release them.
        """
        if not group:
            return 0, 0
        try:
            vectors = self._embed([chunk for item in group for chunk in item.chunks])
            per_document: list[Matrix | RAGForgeError] = []
            offset = 0
            for item in group:
                per_document.append(vectors[offset : offset + len(item.chunks)])
                offset += len(item.chunks)
        except RAGForgeError:
            # One bad document must not take the whole group down: embed each
            # document on its own to find out which one fails.
            per_document = []
            for item in group:
                try:
                    per_document.append(self._embed(item.chunks))
                except RAGForgeError as exc:
                    per_document.append(exc)
        released_documents = released_chunks = 0
        for item, result in zip(group, per_document, strict=True):
            document = item.document
            if isinstance(result, RAGForgeError):
                outcome.fail(document, result)
                released_documents += 0 if item.replaces else 1
                released_chunks += len(item.chunks)
                continue
            version = DocumentVersion(
                document_id=document.document_id,
                content_hash=item.digest,
                source=document.source,
                ingested_at=self._clock(),
                chunk_count=len(item.chunks),
            )
            twin = self.store.find_by_content_hash(item.digest, exclude=document.document_id)
            stale = self.store.replace_document(version, item.chunks, result)
            self._apply(item.chunks, result, stale)
            if twin is not None:
                outcome.duplicates[document.document_id] = twin
            (outcome.updated if item.replaces else outcome.added).append(document.document_id)
            outcome.written += len(item.chunks)
            outcome.removed += len(stale)
        return released_documents, released_chunks

    def delete_documents(self, document_ids: Iterable[str]) -> IngestReport:
        started = time.perf_counter()
        deleted: list[str] = []
        failures: list[IngestFailure] = []
        removed = 0
        for document_id in document_ids:
            if self.store.get_document_version(document_id) is None:
                failures.append(
                    IngestFailure(
                        source=document_id,
                        error_type="IndexStateError",
                        message="no such document in the index",
                    )
                )
                continue
            stale = self.store.delete_document(document_id)
            self._apply([], None, stale)
            deleted.append(document_id)
            removed += len(stale)
        if deleted:
            self._refresh_manifest()
        return IngestReport(
            deleted=tuple(deleted),
            failures=tuple(failures),
            chunks_removed=removed,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def _embed(self, chunks: Sequence[Chunk]) -> Matrix:
        dimension = self.embedder.identity.dimension
        parts = []
        for start in range(0, len(chunks), self.embed_batch_size):
            batch = chunks[start : start + self.embed_batch_size]
            vectors = self.embedder.embed_documents([chunk.text for chunk in batch])
            parts.append(validate_vectors(vectors, len(batch), dimension))
        return np.concatenate(parts, axis=0)

    def _apply(self, chunks: Sequence[Chunk], vectors: Matrix | None, stale: Sequence[str]) -> None:
        if stale:
            self.sparse.delete(stale)
            self.dense.delete(stale)
            for listener in self._listeners:
                listener.chunks_removed(stale)
        if chunks and vectors is not None:
            self.sparse.upsert(chunks)
            self.dense.upsert(chunks, vectors)
            for listener in self._listeners:
                listener.chunks_added(chunks)

    # ------------------------------------------------------------------ reads

    def get_chunks(self, chunk_ids: Sequence[str]) -> list[Chunk]:
        return self.store.get_chunks(chunk_ids)

    def get_document_chunks(self, document_id: str) -> list[Chunk]:
        return self.store.get_document_chunks(document_id)

    def get_section_chunks(self, section_id: str) -> list[Chunk]:
        return self.store.get_section_chunks(section_id)

    def close(self) -> None:
        self.dense.close()
        self.embedder.close()
        self.store.close()
