# ADR 0003: Index persistence and consistency

Status: accepted (2027-01-01)

## Decision

One SQLite file per index directory is the single durable source of truth. It
stores document versions, chunks (as JSON), embedding vectors (little-endian
float32 blobs) and the index manifest.

- Replacing or deleting a document is one transaction covering its metadata,
  all chunks and all vectors. After a crash a document is either fully present
  or fully absent.
- The BM25 index and the exact NumPy dense index are *derived* state. They are
  rebuilt from the store each time an index is opened. Nothing is re-embedded,
  and derived state cannot be stale after a restart.
- The manifest records schema version, embedding identity (name, revision,
  dimension), chunking identity (name, version, tokenizer, parameters), counts
  and a content version hash. Opening an index with a different embedding
  model or chunking configuration raises `IndexCompatibilityError`.
- If a crash happens after a document commit but before the manifest update,
  the manifest is behind the store. This is detected on open (counts or
  content hash differ) and the manifest is recomputed; `CorpusIndex.recovered`
  reports it.
- `manifest.json` next to the store is a human-readable mirror, written
  atomically (temp file plus `os.replace`).

## What is not claimed

- No multi-store ACID. An external dense backend (Qdrant) is outside the
  SQLite transaction. It is reconciled on open and by `ragforge index rebuild`.
- One writer process per index directory. A second writer gets SQLite's
  `database is locked` error. Concurrent readers in one process are supported.
- Opening cost grows linearly with the corpus (BM25 postings are rebuilt in
  memory). This is a deliberate trade-off for laptop-scale corpora; see the
  benchmark report for measured load times.

## Alternatives considered

- Persisting BM25 postings and a memory-mapped vector file: faster opens, but
  two more artifacts that can disagree with the metadata store.
- Pickle for index snapshots: rejected; unpickling is unsafe on untrusted
  files.
