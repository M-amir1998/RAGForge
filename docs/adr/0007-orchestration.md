# ADR 0007: Orchestration without a framework

Status: accepted (2027-01-01)

## Context

Nine strategies have to share retrieval, context assembly, generation,
citation validation, budgets and tracing, while each keeps a control flow
that can be tested on its own. LangChain, LlamaIndex and LangGraph offer
orchestration primitives.

## Decision

Strategies are plain Python classes with two methods, `retrieve` and
`answer`. They receive a `Toolbox` and a `RunContext`:

- The `Toolbox` exposes `search`, `search_many`, `rerank`, `assemble` and
  `complete`. It is the only way to reach retrievers, rerankers and the
  generator. Each method charges the budget and writes a typed trace event.
- The `RunContext` holds the budget counters, the cancellation token, the
  clock and the list of trace events for one run.
- Control flow is ordinary code: `if`, bounded `for` loops, early returns.
  Every loop has an explicit parameter bound and is also stopped by the run
  budget.
- The agentic strategy is an explicit state machine with a closed set of
  validated tool actions.
- Shared answer handling (`generate_draft`, `finish_draft`, `abstain`) lives
  in `ragforge.strategies.common`.

No orchestration framework is used and none is a dependency.

## Rationale

- The control flows are short (50 to 250 lines each). Expressing them as
  graphs or chains would add a layer to learn and debug without removing
  code.
- Budgets, cancellation and tracing need to be enforced at one choke point.
  Owning that point (the toolbox) is simpler than adapting a framework's
  callbacks.
- The core must work offline with three small dependencies; frameworks bring
  large transitive dependency sets and frequent API changes.
- Deterministic tests need injectable fakes and a fake clock, which plain
  constructor injection gives for free.

## Consequences

- No ready-made integrations. Adapters for providers, vector stores and
  loaders are written here, behind small protocols.
- Users of those frameworks can still wrap a `RAGPipeline` or a single
  component; nothing prevents it, and nothing depends on it.
- Streaming output and asynchronous strategies are not supported. The
  pipeline is synchronous; the HTTP service runs it in a thread pool.
