# ADR 0002: Core contracts

Status: accepted (2027-01-01)

## Decision

- Domain entities (`Document`, `Chunk`, `RetrievedChunk`, `Evidence`,
  `Citation`, `AnswerResult`, manifests) are frozen pydantic models that
  reject unknown fields. They serialize to JSON without custom code and a
  typo in stored data is an error.
- Components are structural `Protocol`s in `ragforge.contracts.protocols`
  (`Chunker`, `Embedder`, `SparseIndex`, `DenseIndex`, `Retriever`,
  `Reranker`, `QueryTransformer`, `Generator`, `GraphStore`, `Strategy`,
  `CitationValidator`). No base classes are required; any object with the
  right methods works. Each protocol documents its invariants, and
  `tests/contract` runs the same checks against every bundled implementation.
- Identifiers are content-derived: a document id comes from its logical
  source name, a chunk id from document id, document content hash and
  character span. Re-ingesting identical content is therefore a no-op and a
  changed document can never keep stale chunk ids.
- All errors raised on purpose derive from `RAGForgeError`; provider errors
  carry `retryable` and `status`.
- One mutable object per run, `RunContext`, holds budgets, cancellation, the
  clock and the trace. Strategies are stateless.
- Components are selected by *name* through `ragforge.registry`. A config
  file can never cause an import of arbitrary code.

## Alternatives considered

- Plain dataclasses: lighter, but validation and JSON round-tripping would
  have to be written by hand for every entity.
- Abstract base classes: force inheritance on user code for no benefit.
- Entry-point plugins: useful later; an explicit registry is simpler to audit
  and has no import-time side effects. The registry API would stay the same.
