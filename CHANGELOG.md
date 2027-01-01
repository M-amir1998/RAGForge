# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/). Before 1.0, minor versions may
contain breaking changes; they are listed under "Changed".

## [Unreleased]

First development series (`0.1.0.dev0`). Not published to PyPI.

### Added

- Package `ragforge` (distribution `ragforge-amir`): typed domain models,
  component protocols, strict versioned configuration, error hierarchy.
- Ingestion of UTF-8 text, Markdown, HTML and PDF (optional) with size
  limits, safe discovery and per-file failure reports.
- Fixed, recursive, Markdown-structure and semantic chunkers with exact
  source spans.
- SQLite store with per-document atomic updates; BM25 and exact dense
  indexes rebuilt from it; manifest compatibility checks; crash recovery.
- Embedders: deterministic hashing test embedder, sentence-transformers
  adapter, bounded query cache.
- Retrieval: BM25, dense, hybrid (RRF); lexical, MMR and cross-encoder
  rerankers; query rewriting and decomposition; context assembly with token
  budget, redundancy removal, parent expansion, compression and an injection
  heuristic.
- Generation providers: extractive demo generator, Ollama, OpenAI-compatible
  HTTP, local Transformers, record/replay.
- Grounding: citation parsing and integrity validation, lexical and
  model-based support checks, retrieval sufficiency grading.
- Nine strategies (naive, hybrid, advanced, graph, corrective, self-eval,
  adaptive, agentic, multi-hop) and a BM25 baseline, sharing budgets,
  tracing and citation validation.
- Evidence graph with rule-based extraction and bounded traversal.
- Evaluation harness: metrics, dataset adapters (fixture, BEIR, HotpotQA),
  checksummed downloads, resumable runner, Markdown/HTML/SVG reports, run
  comparison.
- Qdrant dense backend (embedded local mode or server), reconciled against
  the SQLite store on open.
- Optional HTTP service (`ragforge serve`): health, readiness, query and
  strategy endpoints, one error shape, bounded concurrency, timeouts with
  cooperative cancellation, optional bearer token, versioned OpenAPI.
- Observability: pipeline observers, opt-in JSON logging with redaction,
  Prometheus metrics, OpenTelemetry export of recorded traces.
- CLI: `doctor`, `init`, `ingest`, `ask`, `retrieve`, `strategies list`,
  `index ...`, `benchmark ...`, `data ...`, `serve`.
- Benchmark results with raw records under `benchmarks/results/`: SciFact
  retrieval with real embeddings, and all nine strategies on a HotpotQA
  sample with recorded Claude responses.
- Guides, architecture overview, ADRs, research references and licences.
- One configuration preset per strategy under `configs/strategies/`.
- Jenkinsfile and the portable `scripts/ci.py` runner; packaging tests that
  install the wheel and sdist into clean environments; regression tests for
  defects found during development.

### Changed

- README links and chart images are absolute URLs, so they work on a
  package index page.
- The `Operating System :: POSIX :: Linux` classifier is gone until the test
  suite has run on Linux.

### Known limitations

- Ollama, local Transformers and OpenAI-compatible backends are tested
  against fake transports only.
- Docker files are unvalidated; Linux and macOS are untested; Jenkins has not
  executed the pipeline.
- No Neo4j adapter, no LLM-based graph extraction, no hosted-provider run.
