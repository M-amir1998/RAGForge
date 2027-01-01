# ADR 0008: CPU and resource limits

Status: accepted (2027-01-01)

## Context

The reference machine is a 16 GB laptop without a GPU that is usually running
other programs. The package must be usable there, and must not surprise a
user with downloads, memory spikes or unbounded loops.

## Decision

- **CPU only.** Model adapters load on the CPU. No GPU code path is tested.
- **Nothing heavy by default.** The default embedder and generator are
  deterministic test components. Real models are opt-in through
  configuration and optional extras, load lazily on first use and are loaded
  once per pipeline.
- **Explicit limits everywhere**, all configurable and all enforced with
  typed errors or reported failures: file size, documents, chunks, query and
  answer length, retrieval depth, reranker candidates and batch size,
  embedding batch size and thread count, evidence tokens and items, graph
  nodes, fan-out, hops and expanded chunks, query-cache entries, model calls,
  retrieval calls, tool calls, prompt tokens and wall time per question,
  concurrent and waiting HTTP requests, request body size, response size of
  provider calls, dataset download size.
- **Exact search.** Dense search is a brute-force matrix product. At laptop
  scale it is fast enough, it is exact, and it has no index-build step or
  recall parameter to tune. Qdrant is available for larger corpora.
- **Derived state in memory.** BM25, the dense matrix and the graph are
  rebuilt from SQLite on open. This trades start-up time and memory, both
  linear in corpus size, for simplicity and consistency.
- **Sequential benchmarks.** The runner opens one pipeline at a time, so only
  one set of models is in memory. Jenkins builds do not run concurrently.
- **Generation models are not run on the reference laptop.** Local backends
  (Ollama, Transformers) are implemented and tested at the wire or loader
  level. Real-model answer evaluation uses recorded responses.

## Measured on the reference machine

See `benchmarks/results/` for the numbers of committed runs (index build time
and throughput, index size, load time, query latency percentiles, peak
process memory). They are measurements of one machine under normal desktop
load, not guarantees.

## Consequences

- Corpus size is bounded by memory: roughly 1.5 KB per chunk for vectors at
  384 dimensions plus BM25 postings and chunk text.
- Start-up time grows with the corpus.
- Throughput of the HTTP service is limited by the interpreter lock for the
  pure-Python parts.
