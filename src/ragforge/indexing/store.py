"""SQLite store: the durable source of truth for documents, chunks and vectors.

Consistency model
-----------------
* One SQLite file holds document versions, chunks, their embedding vectors and
  the index manifest. Replacing or deleting a document is a single
  transaction, so a document is either completely present (metadata, all
  chunks, all vectors) or completely absent, even after a crash.
* The in-memory BM25 and NumPy indexes are *derived* state, rebuilt from this
  store every time an index is opened. They can therefore never disagree with
  it after a restart.
* An external dense backend (Qdrant) is not covered by the SQLite transaction.
  It is reconciled against the store on open and by ``ragforge index rebuild``.

Concurrency: one process at a time should write to an index directory. Inside
a process every call is serialized by a lock; SQLite's own file locking turns
a second writer process into a ``database is locked`` error, not corruption.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ragforge.contracts.errors import IndexStateError
from ragforge.contracts.ids import stable_hash
from ragforge.contracts.models import Chunk, DocumentVersion, IndexManifest
from ragforge.contracts.protocols import Matrix

STORE_SCHEMA_VERSION = 1
STORE_FILENAME = "store.sqlite3"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    source TEXT NOT NULL,
    ingested_at TEXT NOT NULL,
    chunk_count INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    section_id TEXT,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_by_document ON chunks(document_id, ordinal);
CREATE INDEX IF NOT EXISTS chunks_by_section ON chunks(section_id, ordinal);
CREATE TABLE IF NOT EXISTS vectors (
    chunk_id TEXT PRIMARY KEY REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    vector BLOB NOT NULL
);
"""


class SQLiteStore:
    """Transactional storage for one index directory."""

    def __init__(self, directory: Path, *, create: bool) -> None:
        self.directory = directory
        self.path = directory / STORE_FILENAME
        if not create and not self.path.is_file():
            raise IndexStateError(f"no index found at {directory} (missing {STORE_FILENAME})")
        directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        try:
            self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA synchronous = FULL")
            self._conn.executescript(_SCHEMA)
            self._check_schema()
        except sqlite3.DatabaseError as exc:
            raise IndexStateError(f"index store at {self.path} is unreadable: {exc}") from exc

    def _check_schema(self) -> None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = 'store_schema'").fetchone()
        if row is None:
            self._conn.execute(
                "INSERT INTO meta(key, value) VALUES ('store_schema', ?)",
                (str(STORE_SCHEMA_VERSION),),
            )
        elif int(row[0]) != STORE_SCHEMA_VERSION:
            raise IndexStateError(
                f"index store schema {row[0]} is not supported (expected {STORE_SCHEMA_VERSION}); "
                "rebuild the index with this version of RAGForge"
            )

    # ------------------------------------------------------------------ transactions

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Group writes atomically. Rolls back on any exception."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    # ------------------------------------------------------------------ manifest

    def read_manifest(self) -> IndexManifest | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = 'manifest'").fetchone()
        return None if row is None else IndexManifest.model_validate_json(row[0])

    def write_manifest(self, manifest: IndexManifest) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO meta(key, value) VALUES ('manifest', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (manifest.model_dump_json(),),
            )

    # ------------------------------------------------------------------ documents

    def get_document_version(self, document_id: str) -> DocumentVersion | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT document_id, content_hash, source, ingested_at, chunk_count "
                "FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return None if row is None else _version(row)

    def find_by_content_hash(self, content_hash: str, exclude: str) -> str | None:
        """Id of another stored document with the same content, if any."""
        with self._lock:
            row = self._conn.execute(
                "SELECT document_id FROM documents WHERE content_hash = ? AND document_id != ? "
                "ORDER BY document_id LIMIT 1",
                (content_hash, exclude),
            ).fetchone()
        return None if row is None else str(row[0])

    def document_versions(self) -> list[DocumentVersion]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT document_id, content_hash, source, ingested_at, chunk_count "
                "FROM documents ORDER BY document_id"
            ).fetchall()
        return [_version(row) for row in rows]

    def replace_document(
        self, version: DocumentVersion, chunks: Sequence[Chunk], vectors: Matrix
    ) -> list[str]:
        """Store a document version with its chunks and vectors, atomically.

        Returns the ids of chunks that belonged to the previous version and
        were removed (stale-chunk cleanup).
        """
        if len(chunks) != len(vectors):
            raise ValueError("one vector is required per chunk")
        blobs = np.ascontiguousarray(vectors, dtype="<f4")
        with self.transaction():
            stale = self._chunk_ids_of(version.document_id)
            self._conn.execute(
                "DELETE FROM documents WHERE document_id = ?", (version.document_id,)
            )
            self._conn.execute(
                "INSERT INTO documents"
                "(document_id, content_hash, source, ingested_at, chunk_count) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    version.document_id,
                    version.content_hash,
                    version.source,
                    version.ingested_at,
                    len(chunks),
                ),
            )
            self._conn.executemany(
                "INSERT INTO chunks(chunk_id, document_id, ordinal, section_id, payload) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (c.chunk_id, c.document_id, c.ordinal, c.section_id, c.model_dump_json())
                    for c in chunks
                ],
            )
            self._conn.executemany(
                "INSERT INTO vectors(chunk_id, vector) VALUES (?, ?)",
                [(chunk.chunk_id, blobs[row].tobytes()) for row, chunk in enumerate(chunks)],
            )
        return stale

    def delete_document(self, document_id: str) -> list[str]:
        """Remove a document; returns the chunk ids that were removed."""
        with self.transaction():
            stale = self._chunk_ids_of(document_id)
            self._conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
        return stale

    def _chunk_ids_of(self, document_id: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT chunk_id FROM chunks WHERE document_id = ? ORDER BY ordinal", (document_id,)
        ).fetchall()
        return [row[0] for row in rows]

    # ------------------------------------------------------------------ chunks

    def get_chunks(self, chunk_ids: Sequence[str]) -> list[Chunk]:
        """Chunks in the requested order; unknown ids are skipped."""
        found: dict[str, Chunk] = {}
        with self._lock:
            for start in range(0, len(chunk_ids), 500):
                batch = list(chunk_ids[start : start + 500])
                marks = ",".join("?" * len(batch))
                rows = self._conn.execute(
                    f"SELECT payload FROM chunks WHERE chunk_id IN ({marks})",
                    batch,
                ).fetchall()
                for (payload,) in rows:
                    chunk = Chunk.model_validate_json(payload)
                    found[chunk.chunk_id] = chunk
        return [found[chunk_id] for chunk_id in chunk_ids if chunk_id in found]

    def get_document_chunks(self, document_id: str) -> list[Chunk]:
        return self._select_chunks("document_id = ?", document_id)

    def get_section_chunks(self, section_id: str) -> list[Chunk]:
        return self._select_chunks("section_id = ?", section_id)

    def _select_chunks(self, where: str, value: str) -> list[Chunk]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT payload FROM chunks WHERE {where} ORDER BY document_id, ordinal",
                (value,),
            ).fetchall()
        return [Chunk.model_validate_json(payload) for (payload,) in rows]

    def iter_chunks_with_vectors(
        self, dimension: int, batch_size: int = 512
    ) -> Iterator[tuple[list[Chunk], Matrix]]:
        """Stream every chunk with its vector in a stable order (index rebuild)."""
        last = ""
        while True:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT c.chunk_id, c.payload, v.vector FROM chunks c "
                    "JOIN vectors v ON v.chunk_id = c.chunk_id "
                    "WHERE c.chunk_id > ? ORDER BY c.chunk_id LIMIT ?",
                    (last, batch_size),
                ).fetchall()
            if not rows:
                return
            last = rows[-1][0]
            matrix = np.empty((len(rows), dimension), dtype=np.float32)
            for position, (chunk_id, _, blob) in enumerate(rows):
                if len(blob) != dimension * 4:
                    raise IndexStateError(
                        f"stored vector for chunk {chunk_id} has {len(blob) // 4} dimensions, "
                        f"expected {dimension}"
                    )
                matrix[position] = np.frombuffer(blob, dtype="<f4")
            yield [Chunk.model_validate_json(payload) for _, payload, _ in rows], matrix

    # ------------------------------------------------------------------ integrity

    def counts(self) -> tuple[int, int]:
        with self._lock:
            documents = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunks = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return int(documents), int(chunks)

    def content_version(self) -> str:
        """Hash of all ``(document_id, content_hash)`` pairs currently stored."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT document_id, content_hash FROM documents ORDER BY document_id"
            ).fetchall()
        return stable_hash(*(f"{doc}={digest}" for doc, digest in rows))[:16]

    def integrity_problems(self) -> list[str]:
        """Cheap structural checks; an empty list means the store is consistent."""
        problems: list[str] = []
        with self._lock:
            result = self._conn.execute("PRAGMA quick_check").fetchone()[0]
            if result != "ok":
                problems.append(f"sqlite quick_check: {result}")
            missing = self._conn.execute(
                "SELECT COUNT(*) FROM chunks c LEFT JOIN vectors v ON v.chunk_id = c.chunk_id "
                "WHERE v.chunk_id IS NULL"
            ).fetchone()[0]
            if missing:
                problems.append(f"{missing} chunks have no stored vector")
            mismatched = self._conn.execute(
                "SELECT COUNT(*) FROM documents d WHERE d.chunk_count != "
                "(SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.document_id)"
            ).fetchone()[0]
            if mismatched:
                problems.append(f"{mismatched} documents have an unexpected number of chunks")
        return problems

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _version(row: tuple[str, str, str, str, int]) -> DocumentVersion:
    return DocumentVersion(
        document_id=row[0],
        content_hash=row[1],
        source=row[2],
        ingested_at=row[3],
        chunk_count=row[4],
    )


def export_manifest(manifest: IndexManifest) -> str:
    """Human-readable JSON mirror of the manifest written next to the store."""
    return json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
