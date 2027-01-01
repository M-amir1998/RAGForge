# Indexing, persistence and resource management

## What is stored where

```
<index.path>/
  store.sqlite3     documents, chunks (text + provenance), vectors, manifest
  manifest.json     human-readable copy of the manifest
```

`store.sqlite3` is the single source of truth. The BM25 index, the exact
dense index and the evidence graph live in memory and are rebuilt from the
store each time an index is opened. Nothing is re-embedded on open.

## Ingestion semantics

- **Identity.** A file ingested from a directory is stored under the logical
  source `<directory name>/<relative posix path>`; a single file under its
  name. The document id is derived from that source, so ids are the same on
  every machine. Chunk ids are derived from document id, document content
  hash and character span.
- **Idempotent.** Ingesting unchanged content does nothing (`unchanged` in
  the report). Changed content replaces the document: old chunks and vectors
  are removed in the same transaction that adds the new ones.
- **Atomic per document.** After a crash a document is either fully stored or
  absent. If the crash happened before the manifest was updated, the manifest
  is recomputed on the next open.
- **Failures are reported, not hidden.** Unsupported types, invalid UTF-8,
  oversized files, empty documents, unsafe symlinks and limit violations
  appear in `report.failures` with the source and the reason; the rest of the
  batch is still ingested. The CLI exits with code 3 in that case.
- **Duplicates.** Two sources with identical content are both ingested and
  listed in `report.duplicate_content`.
- **Deletion.** `pipeline.delete([...])`, `ragforge index delete`, or
  `ingest(..., prune=True)` for files that disappeared from a directory.
- **No URL ingestion.** Only local paths given by the operator are read.

Normalization applied before hashing and chunking: Unicode NFC, `\r\n` and
`\r` to `\n`, removal of BOM and control characters, trailing spaces per line
stripped, three or more newlines collapsed to two, ends stripped. Chunk spans
are character offsets into this normalized text, and slicing the document
with a span returns exactly the chunk text.

### Formats

| Format | Notes |
|---|---|
| `.txt`, `.text`, `.rst` | UTF-8 (BOM accepted); invalid bytes are an error |
| `.md`, `.markdown` | kept as Markdown source; first `#` heading becomes the title |
| `.html`, `.htm` | visible text via the standard-library parser; scripts and styles dropped; layout flattened |
| `.pdf` | text layer via `pypdf` (`pdf` extra). Scanned pages without a text layer produce an error (no OCR). Tables and multi-column order may be scrambled. Page numbers are recorded; byte offsets are not. |

Register your own loader with `pipeline.loaders.register(loader)`.

## Chunking

| Strategy | Behaviour |
|---|---|
| `fixed` | sliding window of `chunk_tokens` tokens advancing by `chunk_tokens - overlap_tokens` |
| `recursive` | whole paragraphs when they fit, else sentences, else token windows; overlap is made of whole trailing units |
| `markdown` | a heading starts a new section and chunk; chunks record the heading path and a section id (used by parent expansion); fenced code is never read as headings; a table stays in one unit when it fits |
| `semantic` | boundary where the similarity of neighbouring sentence embeddings falls below `semantic_threshold`; at most 2,000 sentences per document are embedded for this, the rest falls back to `recursive` |

## Manifest and compatibility

`ragforge index info` shows the manifest: schema version, embedding identity
(name, revision, dimension, kind), chunking identity (name, version,
tokenizer, parameters), counts and a content version that changes with every
content change. Citations carry the content version they were produced from.

Opening an index with a different embedding model, revision, dimension or
chunking configuration raises `IndexCompatibilityError`. There is no in-place
migration: build a new index in a new directory.

## Concurrency

- One process should write to an index directory at a time. A second writer
  gets SQLite's "database is locked" error.
- Inside one process, `ask` and `retrieve` may run concurrently from several
  threads; `ingest`, `ingest_documents` and `delete` wait for running queries
  and then run alone.
- Several processes can open the same index read-only, but each loads its own
  copy of the in-memory indexes and models.

## Resource use

Memory grows linearly with the corpus: BM25 postings, a `chunks x dimension`
float32 matrix (about 1.5 KB per chunk at 384 dimensions) and, if enabled,
the graph. Opening an index reads all chunks and vectors, so load time also
grows linearly. Measured figures for a 5,183-document corpus are in the
SciFact benchmark report under `benchmarks/results/`.

Hard limits: `limits.max_documents`, `limits.max_chunks`,
`limits.max_file_bytes`, `graph.max_nodes`. Model work is bounded by
`embedding.batch_size`, `embedding.threads` and `reranking.candidates`.

This design targets corpora up to roughly a few hundred thousand chunks on a
laptop. Beyond that, use the Qdrant backend for vectors; BM25 and the graph
remain in memory.

## Qdrant backend

```yaml
index:
  path: .ragforge/index
  dense_backend: qdrant
  qdrant:
    path: .ragforge/qdrant        # embedded local mode, no server
    # url: http://127.0.0.1:6333  # or a Qdrant server
    collection: ragforge
```

Requires the `qdrant` extra. Vectors are still written to the SQLite store
first. Qdrant is not part of that transaction: if the two disagree when an
index is opened (different point counts), all vectors are pushed to Qdrant
again. `ragforge index rebuild` does the same on demand. Filters are applied
by Qdrant. The backend is tested against Qdrant's embedded local mode; it has
not been run against a Qdrant server by the author.

## Caches and cleanup

| Data | Location | Remove with |
|---|---|---|
| index | `index.path` | delete the directory |
| query-embedding cache | process memory | `pipeline.clear_caches()` or restart; `query_cache_size: 0` disables it |
| datasets | `.ragforge/data` or `RAGFORGE_DATA_DIR` | delete the directory |
| model checkpoints | Hugging Face cache (`~/.cache/huggingface`) | `huggingface-cli delete-cache` or delete the directory |
| benchmark indexes | `index_cache` of the benchmark config | delete the directory |
| benchmark runs | `runs/` | delete the run directory |

Deleting a document removes its rows, but SQLite may keep the freed pages
until the file is vacuumed. To be certain that removed text is gone from
disk, build a fresh index and delete the old directory.
