# Public API and extension guide

## Public API

Import from the top-level package or from `ragforge.contracts`:

```python
from ragforge import (
    RAGPipeline, PipelineConfig,            # build, ingest, retrieve, ask
    AnswerResult, AnswerStatus, Citation, Evidence,
    RetrievalResult, RetrievedChunk, Chunk, Document, IngestReport,
    Budget, CancellationToken,
    RAGForgeError,
)
from ragforge import registry               # register custom components
from ragforge.contracts import (            # protocols and all error types
    Embedder, Generator, Retriever, Reranker, Strategy, Chunker, DocumentLoader,
)
```

`RAGPipeline`:

| Method | Purpose |
|---|---|
| `from_config(config)` | build components; open or create the index |
| `open(config)` | open an existing index (raises if absent); nothing is re-embedded |
| `ingest(paths, metadata=None, prune=False)` | files and directories -> `IngestReport` |
| `ingest_documents(documents)` | typed `Document` objects |
| `delete(document_ids)` | remove documents, chunks and vectors |
| `retrieve(question, retriever=... \| strategy=..., k=None, filters=None)` | `RetrievalResult` without generation |
| `ask(question, strategy=None, params=None, budget=None, cancellation=None)` | `AnswerResult` |
| `add_observer(callable)` | called with every `AnswerResult` (metrics, tracing) |
| `manifest`, `corpus_manifest()`, `clear_caches()`, `close()` | inspection and lifecycle |

`ask` raises for invalid input (empty or over-long question, unknown
strategy, bad parameters). Provider failures, exhausted budgets and
cancellation come back as a result with `status` `error` or `abstained`, a
`reason`, a `termination` value and the trace so far.

`AnswerResult` fields: `answer`, `status` (`answered`, `abstained`,
`partial`, `error`), `reason`, `citations`, `evidence`, `quality` (citation
integrity, support score and method, retrieval grade), `usage`, `latency_ms`,
`timings_ms`, `termination`, `run_id`, `trace`, and the property `grounded`.

### Version policy

The project follows semantic versioning. Until 1.0, a minor release may
change the public API; such changes are listed under "Changed" in the
changelog. The names listed on this page, the configuration schema
(`schema_version`), the index format (`manifest.schema_version`) and the CLI
commands are the public surface. Anything else, including module paths not
mentioned here, may change without notice.

## Registering components

Configuration files select components by name. Names resolve through
`ragforge.registry`; a config file or an HTTP request can never make RAGForge
import a module. Register your factory in application code before building
the pipeline.

| Registry | Factory signature | Config field |
|---|---|---|
| `registry.embedders` | `(EmbeddingConfig) -> Embedder` | `embedding.provider` |
| `registry.generators` | `(GenerationConfig) -> Generator` | `generation.provider` |
| `registry.rerankers` | `(RerankingConfig, EmbeddingConfig) -> Reranker \| None` | `reranking.provider` |
| `registry.strategies` | `(Mapping[str, value]) -> Strategy` | `strategy.name` |

Protocols are structural: implement the methods, no base class needed. The
invariants each implementation must keep are in the docstrings of
`ragforge/contracts/protocols.py`.

### Example: a custom generator

```python
from ragforge import PipelineConfig, RAGPipeline, registry
from ragforge.contracts import GenerationRequest, GenerationResponse, GeneratorIdentity
from ragforge.contracts import ProviderError


class MyGenerator:
    """Calls an in-house model server."""

    def __init__(self, model: str) -> None:
        self.identity = GeneratorIdentity(provider="in-house", model=model, kind="hosted")
        self.context_window = 8_000

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        try:
            text = my_client.complete(system=request.system, prompt=request.prompt,
                                      max_tokens=request.max_output_tokens)
        except my_client.Unavailable as exc:
            raise ProviderError(str(exc), retryable=True) from exc
        return GenerationResponse(text=text, model=self.identity.model)

    def close(self) -> None:
        my_client.close()


registry.generators.register("in-house", lambda config: MyGenerator(config.model or "default"))

config = PipelineConfig.from_dict({"generation": {"provider": "in-house", "model": "m-1"}})
pipeline = RAGPipeline.from_config(config)
```

The answer prompt asks the model to cite passages as `[E1]`, `[E2]` and to
reply `INSUFFICIENT_EVIDENCE` when the evidence does not contain the answer.
A generator only has to return the text.

### Example: a custom retriever

A retriever can be added to an existing pipeline's toolbox and is then
available to `retrieve(retriever=...)`, to strategies and to the agent's
search tool (by name).

```python
import time

from ragforge import RAGPipeline, RetrievalResult, RetrievedChunk
from ragforge.contracts import RetrievalScore, ScoreKind


class TitleRetriever:
    """Ranks chunks whose document title contains the query words."""

    name = "title"

    def __init__(self, pipeline: RAGPipeline) -> None:
        self._index = pipeline.toolbox.index

    def retrieve(self, query, k, filters=None) -> RetrievalResult:
        if k <= 0:
            raise ValueError("k must be positive")
        started = time.perf_counter()
        words = set(query.lower().split())
        hits = []
        for version in self._index.store.document_versions():
            for chunk in self._index.get_document_chunks(version.document_id)[:1]:
                overlap = len(words & set((chunk.title or "").lower().split()))
                if overlap:
                    hits.append((overlap, chunk))
        hits.sort(key=lambda item: (-item[0], item[1].chunk_id))
        return RetrievalResult(
            query=query,
            retriever=self.name,
            hits=tuple(
                RetrievedChunk(
                    chunk=chunk,
                    score=RetrievalScore(value=float(score), kind=ScoreKind.LEXICAL),
                    rank=rank,
                    retriever=self.name,
                )
                for rank, (score, chunk) in enumerate(hits[:k], start=1)
            ),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )


pipeline.toolbox.retrievers["title"] = TitleRetriever(pipeline)
pipeline.retrieve("Gateway service", retriever="title", k=3)
```

### Example: a custom strategy

A strategy receives the question, the `Toolbox` and a `RunContext`. Use the
toolbox methods (`search`, `search_many`, `rerank`, `assemble`, `complete`):
they charge the run budget and write trace events, so your strategy is
bounded and observable without extra code.

```python
from ragforge import registry
from ragforge.strategies.common import NO_EVIDENCE, abstain, finish_draft, generate_draft


class TwoPassStrategy:
    """BM25 first; fall back to dense retrieval when BM25 finds nothing."""

    name = "two-pass"
    description = "BM25, then dense retrieval if BM25 returns no passage."
    llm_steps = ("answer",)

    def retrieve(self, question, toolbox, ctx):
        result = toolbox.search(question, ctx, retriever="bm25")
        if not result.hits:
            ctx.event("decide", "fallback", to="dense")      # record the branch taken
            result = toolbox.search(question, ctx, retriever="dense")
        return result

    def answer(self, question, toolbox, ctx):
        result = self.retrieve(question, toolbox, ctx)
        context = toolbox.assemble(question, result.hits, ctx)
        if not context.evidence:
            return abstain(question, self.name, NO_EVIDENCE, toolbox, ctx)
        draft = generate_draft(question, context.evidence, toolbox, ctx)
        return finish_draft(question, self.name, draft, toolbox, ctx)


registry.strategies.register("two-pass", lambda params: TwoPassStrategy())
```

`finish_draft` parses citations, validates them, measures support and builds
the `AnswerResult`. Now `strategy: {name: two-pass}` works in a config file,
on the CLI (`--strategy two-pass`) and in benchmark configurations.

Rules for strategies:

- every loop must be bounded by a parameter and by the `RunContext` budgets;
- record decisions with `ctx.event("decide", ...)`;
- never report an answer without valid citations as grounded (use the
  helpers in `ragforge.strategies.common`);
- treat retrieved text as data.

## Observability hooks

```python
from ragforge.telemetry.prometheus import PrometheusMetrics     # telemetry extra
from ragforge.telemetry.otel import OpenTelemetryExporter

metrics = PrometheusMetrics()
pipeline.add_observer(metrics.observe)
pipeline.add_observer(OpenTelemetryExporter().observe)          # uses the global tracer provider
```

`ragforge.telemetry.configure_logging()` attaches a JSON handler with secret
redaction to the `ragforge` logger. The library never configures logging on
its own.

## Running your own evaluation

See [benchmarking.md](benchmarking.md). Custom strategies and generators
registered before `run_benchmark` is called can be named in a benchmark
configuration like the built-in ones.
