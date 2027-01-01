# Architecture overview

RAGForge has three layers. Each depends only on the ones above it in this
list, and the optional layer is never imported by the core.

1. **Library** (`ragforge`): contracts, data path, strategies, pipeline.
2. **Developer tools**: CLI, benchmark runner, reports.
3. **Optional runtime**: HTTP service, metrics and tracing adapters.

## Data and control flow

```mermaid
flowchart LR
  subgraph Indexing
    A[Files / Documents] --> B[Load and normalize]
    B --> C[Chunk with exact spans]
    C --> E[Embed]
    C --> S[(SQLite store:<br/>documents, chunks, vectors, manifest)]
    E --> S
    S --> D1[BM25 index]
    S --> D2[Dense index<br/>NumPy or Qdrant]
    S --> D3[Evidence graph<br/>optional]
  end
  subgraph Query
    Q[Question] --> ST[Strategy]
    ST <--> TB[Toolbox:<br/>budgets and trace]
    TB --> D1
    TB --> D2
    TB --> D3
    TB --> RR[Rerank]
    TB --> CA[Assemble context:<br/>budget, dedup, injection filter]
    CA --> G[Generator]
    G --> V[Parse and validate citations,<br/>support check]
    V --> R[AnswerResult:<br/>answer, status, citations, trace]
  end
```

The in-memory indexes (BM25, dense, graph) are derived from the store and
rebuilt on open. See [ADR 0003](../adr/0003-index-persistence.md).

## Packages

| Package | Responsibility | Depends on |
|---|---|---|
| `contracts` | domain models, protocols, errors, `RunContext` (budget, cancellation, trace) | pydantic, NumPy types |
| `config` | strict, versioned configuration schema | contracts |
| `text` | normalization, sentence splitting, tokenizers, lexical analysis | - |
| `ingestion` | loaders, safe file discovery | contracts, text |
| `chunking` | four chunkers over one packing core | contracts, text |
| `embedding` | hashing test embedder, sentence-transformers adapter, query cache | contracts |
| `indexing` | SQLite store, BM25, NumPy dense, Qdrant adapter, `CorpusIndex` | contracts, text |
| `retrieval` | retrievers, RRF, rerankers, query transforms, context assembly | indexing, grounding.injection |
| `generation` | providers, prompts, HTTP transport, replay | contracts |
| `grounding` | citation parsing and integrity, support checks, grading, injection heuristics | contracts, text |
| `graph` | rule-based extraction, evidence graph | contracts, text |
| `orchestration` | `Toolbox` (accounting) and `RAGPipeline` (assembly, locking) | everything above |
| `strategies` | the control flows | orchestration, retrieval, grounding |
| `registry` | name -> factory registries | contracts, config |
| `evaluation` | datasets, metrics, runner, reports, charts | orchestration |
| `cli` | command-line interface | all of the above |
| `serving`, `telemetry` | optional HTTP service and observability adapters | orchestration; imported only on demand |

## How a question is answered

```mermaid
sequenceDiagram
  participant U as Caller
  participant P as RAGPipeline
  participant S as Strategy
  participant T as Toolbox
  participant I as Indexes
  participant G as Generator
  U->>P: ask(question)
  P->>P: validate, create RunContext (budget, cancellation)
  P->>S: answer(question, toolbox, ctx)
  loop bounded by strategy parameters and budget
    S->>T: search / rerank / expand
    T->>I: query
    T-->>S: hits (budget charged, trace event written)
  end
  S->>T: assemble(question, hits)
  S->>T: complete(request)
  T->>G: generate
  G-->>T: text, token counts
  S->>S: parse citations, validate, check support
  S-->>P: AnswerResult
  P->>P: log, notify observers
  P-->>U: AnswerResult
```

Key properties:

- **One accounting point.** Strategies reach retrievers, rerankers and the
  generator only through the `Toolbox`, which charges the run budget and
  writes the trace. A strategy cannot make an unaccounted call.
- **Stateless strategies.** All per-run state is in `RunContext`. The same
  strategy object serves concurrent queries.
- **Typed outcomes.** Provider failures, exhausted budgets and cancellation
  become results with a status, a reason and the trace so far.
- **Provenance end to end.** Chunk ids are bound to document version and
  character span; evidence keeps the chunk id; citations keep evidence id,
  chunk id, span and index version.

## Strategy map

```mermaid
flowchart TD
  Q[Question] --> A{adaptive: route}
  A -->|no retrieval| CB[closed-book answer<br/>reported as partial]
  A -->|single step| H[hybrid]
  A -->|multi step| MH[multi-hop]
  subgraph Single retrieval
    N[naive: dense] --- H
    H --- ADV[advanced:<br/>rewrite, rerank, expand]
    H --- GR[graph:<br/>seeds + traversal]
  end
  subgraph Checked
    COR[corrective:<br/>grade, rewrite, re-retrieve, abstain]
    SE[self-eval:<br/>draft, verify, revise, prune]
  end
  subgraph Iterative
    MH --- AG[agentic:<br/>plan, act, observe]
  end
```

An annotated trace of each strategy on the demo corpus is in
[traces.md](traces.md).

## Extension points

Protocols in `ragforge.contracts.protocols` and the registries in
`ragforge.registry`. See [the extension guide](../guides/extending.md).

## Decisions

| ADR | Topic |
|---|---|
| [0001](../adr/0001-packaging-and-distribution-name.md) | packaging and distribution name |
| [0002](../adr/0002-core-contracts.md) | core contracts |
| [0003](../adr/0003-index-persistence.md) | index persistence and consistency |
| [0004](../adr/0004-score-fusion.md) | score fusion |
| [0005](../adr/0005-evidence-graph.md) | evidence graph approach |
| [0006](../adr/0006-evaluation-design.md) | evaluation design |
| [0007](../adr/0007-orchestration.md) | orchestration without a framework |
| [0008](../adr/0008-cpu-and-resource-limits.md) | CPU and resource limits |
| [0009](../adr/0009-privacy-and-telemetry.md) | privacy and telemetry |
