"""``RAGPipeline``: the public entry point that ties everything together."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import TracebackType

from ragforge import registry
from ragforge._util import ReadWriteLock
from ragforge.chunking import FixedChunker, MarkdownChunker, RecursiveChunker, SemanticChunker
from ragforge.config.schema import PipelineConfig
from ragforge.contracts.errors import (
    BudgetExceededError,
    ConfigError,
    IndexStateError,
    IngestionError,
    LimitExceededError,
    OperationCancelledError,
    ProviderError,
)
from ragforge.contracts.models import (
    AnswerResult,
    AnswerStatus,
    CorpusManifest,
    Document,
    IndexManifest,
    IngestFailure,
    IngestReport,
    Metadata,
    MetadataValue,
    RetrievalResult,
)
from ragforge.contracts.protocols import Chunker, DenseIndex, Embedder, Filters, Strategy, Tokenizer
from ragforge.contracts.runtime import Budget, CancellationToken, RunContext
from ragforge.embedding.cache import CachedEmbedder
from ragforge.graph import EvidenceGraph, RuleEntityExtractor
from ragforge.grounding.support import LexicalSupportChecker
from ragforge.indexing.bm25 import BM25Index
from ragforge.indexing.corpus import CorpusIndex
from ragforge.indexing.dense import NumpyDenseIndex
from ragforge.indexing.store import SQLiteStore
from ragforge.ingestion.discovery import discover
from ragforge.ingestion.loaders import LoaderRegistry, default_loaders
from ragforge.orchestration.toolbox import Toolbox
from ragforge.retrieval.retrievers import BM25Retriever, DenseRetriever, HybridRetriever
from ragforge.strategies import create_strategy
from ragforge.strategies.common import finish
from ragforge.text.tokenize import make_tokenizer

logger = logging.getLogger("ragforge.pipeline")


class RAGPipeline:
    """Index documents and answer questions with a configurable RAG strategy.

    Build one with :meth:`from_config` (creates the index directory if needed)
    or :meth:`open` (requires an existing index; nothing is re-embedded).
    Use it as a context manager, or call :meth:`close`, to release the SQLite
    connection and any loaded models.

    Thread safety: ``ask`` and ``retrieve`` may run concurrently from several
    threads. ``ingest``/``ingest_documents``/``delete`` wait for running
    queries to finish and then run exclusively.
    """

    def __init__(self, config: PipelineConfig, toolbox: Toolbox, loaders: LoaderRegistry) -> None:
        self.config = config
        self.toolbox = toolbox
        self.loaders = loaders
        self._lock = ReadWriteLock()
        self._strategies: dict[tuple[str, tuple[tuple[str, MetadataValue], ...]], Strategy] = {}
        self._observers: list[Callable[[AnswerResult], None]] = []
        self._closed = False

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_config(cls, config: PipelineConfig, *, create: bool = True) -> RAGPipeline:
        """Build all components and open (or create) the index."""
        tokenizer = make_tokenizer(config.chunking.tokenizer)
        embedder: Embedder = CachedEmbedder(
            registry.embedders.get(config.embedding.provider)(config.embedding),
            config.embedding.query_cache_size,
        )
        generator = None
        store = None
        try:
            chunker = _build_chunker(config, tokenizer, embedder)
            generator = registry.generators.get(config.generation.provider)(config.generation)
            reranker = registry.rerankers.get(config.reranking.provider)(
                config.reranking, config.embedding
            )
            directory = Path(config.index.path)
            store = SQLiteStore(directory, create=create)
            dense = _build_dense(config, embedder.identity.dimension)
            index = CorpusIndex(
                directory,
                store=store,
                embedder=embedder,
                chunker=chunker,
                sparse=BM25Index(
                    config.retrieval.bm25.k1,
                    config.retrieval.bm25.b,
                    config.retrieval.bm25.remove_stopwords,
                ),
                dense=dense,
                dense_backend=config.index.dense_backend,
                max_documents=config.limits.max_documents,
                max_chunks=config.limits.max_chunks,
                embed_batch_size=config.embedding.batch_size,
            )
        except BaseException:
            embedder.close()
            if generator is not None:
                generator.close()
            if store is not None:
                store.close()
            raise
        sparse_retriever = BM25Retriever(index.sparse, index)
        dense_retriever = DenseRetriever(index.dense, embedder, index)
        hybrid = HybridRetriever(
            sparse_retriever,
            dense_retriever,
            candidate_k=config.retrieval.candidate_k,
            rrf_k=config.retrieval.rrf_k,
            sparse_weight=config.retrieval.sparse_weight,
            dense_weight=config.retrieval.dense_weight,
        )
        graph = None
        if config.graph.enabled:
            graph = EvidenceGraph(
                RuleEntityExtractor(max_entities=config.graph.max_entities_per_chunk),
                max_nodes=config.graph.max_nodes,
            )
            index.add_listener(graph)
        toolbox = Toolbox(
            config=config,
            index=index,
            tokenizer=tokenizer,
            retrievers={"bm25": sparse_retriever, "dense": dense_retriever, "hybrid": hybrid},
            generator=generator,
            support=LexicalSupportChecker(),
            reranker=reranker,
            graph=graph,
        )
        pipeline = cls(config, toolbox, default_loaders())
        # Fail fast on an unknown strategy name or bad parameters.
        try:
            pipeline._strategy(None, None)
        except BaseException:
            pipeline.close()
            raise
        return pipeline

    @classmethod
    def open(cls, config: PipelineConfig) -> RAGPipeline:
        """Open an existing index for querying; raises ``IndexStateError`` if absent."""
        return cls.from_config(config, create=False)

    def add_observer(self, observer: Callable[[AnswerResult], None]) -> None:
        """Call ``observer`` with every finished answer (metrics, tracing).

        Observers run after the answer is complete and must not raise; an
        exception from one is logged and does not affect the caller.
        """
        self._observers.append(observer)

    # ------------------------------------------------------------------ ingestion

    def ingest(
        self,
        inputs: Sequence[str | Path],
        *,
        metadata: Metadata | None = None,
        prune: bool = False,
    ) -> IngestReport:
        """Ingest files and directories.

        Unsupported, oversized, unreadable and unsafe inputs are reported in
        ``report.failures``; they never abort the batch and are never dropped
        silently. With ``prune=True``, documents that were previously ingested
        from one of the given directories but no longer exist there are
        deleted from the index.
        """
        self._ensure_open()
        started = time.perf_counter()
        files, problems = discover([Path(item) for item in inputs])
        failures = [_failure(source, error) for source, error in problems]
        documents: list[Document] = []
        for item in files:
            try:
                document = self.loaders.load(
                    item.path, source=item.source, max_bytes=self.config.limits.max_file_bytes
                )
            except IngestionError as exc:
                failures.append(_failure(item.source, exc))
                continue
            if metadata:
                document = document.model_copy(
                    update={"metadata": {**document.metadata, **metadata}}
                )
            documents.append(document)
        with self._lock.write():
            report = self.toolbox.index.upsert_documents(documents)
            deleted: tuple[str, ...] = ()
            removed = 0
            if prune:
                stale = self._pruned_ids(inputs, {item.source for item in files})
                pruned = self.toolbox.index.delete_documents(stale)
                deleted, removed = pruned.deleted, pruned.chunks_removed
        return report.model_copy(
            update={
                "failures": (*failures, *report.failures),
                "deleted": deleted,
                "chunks_removed": report.chunks_removed + removed,
                "elapsed_ms": (time.perf_counter() - started) * 1000.0,
            }
        )

    def _pruned_ids(self, inputs: Sequence[str | Path], present: set[str]) -> list[str]:
        prefixes = tuple(f"{Path(item).resolve().name}/" for item in inputs if Path(item).is_dir())
        if not prefixes:
            return []
        return [
            version.document_id
            for version in self.toolbox.index.store.document_versions()
            if version.source.startswith(prefixes) and version.source not in present
        ]

    def ingest_documents(self, documents: Sequence[Document]) -> IngestReport:
        """Upsert already constructed documents (programmatic ingestion)."""
        self._ensure_open()
        with self._lock.write():
            return self.toolbox.index.upsert_documents(documents)

    def delete(self, document_ids: Sequence[str]) -> IngestReport:
        """Delete documents and all their chunks and vectors."""
        self._ensure_open()
        with self._lock.write():
            return self.toolbox.index.delete_documents(document_ids)

    # ------------------------------------------------------------------ queries

    def _strategy(self, name: str | None, params: Mapping[str, MetadataValue] | None) -> Strategy:
        chosen = name or self.config.strategy.name
        if params is None:
            params = self.config.strategy.params if chosen == self.config.strategy.name else {}
        key = (chosen, tuple(sorted(params.items())))
        if key not in self._strategies:
            self._strategies[key] = create_strategy(chosen, params)
        return self._strategies[key]

    def _question(self, question: str) -> str:
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("question must not be empty")
        if len(cleaned) > self.config.limits.max_query_chars:
            raise LimitExceededError(
                f"question has {len(cleaned)} characters; "
                f"limit is {self.config.limits.max_query_chars}"
            )
        return cleaned

    def _context(self, budget: Budget | None, cancellation: CancellationToken | None) -> RunContext:
        return RunContext(
            budget=budget or self.config.budget,
            cancellation=cancellation or CancellationToken(),
            record_content=self.config.privacy.record_content,
        )

    def retrieve(
        self,
        question: str,
        *,
        retriever: str | None = None,
        strategy: str | None = None,
        params: Mapping[str, MetadataValue] | None = None,
        k: int | None = None,
        filters: Filters | None = None,
    ) -> RetrievalResult:
        """Retrieve without generating.

        With ``retriever`` ("bm25", "dense" or "hybrid") a single first-stage
        retriever runs. Otherwise the evidence-gathering part of the selected
        strategy runs (rewriting, reranking, graph expansion, hops...).
        """
        self._ensure_open()
        cleaned = self._question(question)
        ctx = self._context(None, None)
        with self._lock.read():
            if retriever is not None:
                return self.toolbox.search(cleaned, ctx, retriever=retriever, k=k, filters=filters)
            return self._strategy(strategy, params).retrieve(cleaned, self.toolbox, ctx)

    def ask(
        self,
        question: str,
        *,
        strategy: str | None = None,
        params: Mapping[str, MetadataValue] | None = None,
        budget: Budget | None = None,
        cancellation: CancellationToken | None = None,
    ) -> AnswerResult:
        """Answer a question with evidence and citations.

        Provider failures, exhausted budgets and cancellation do not raise:
        they come back as a result whose ``status`` is ``error`` or
        ``abstained`` with a ``reason`` and ``termination`` explaining why, and
        with the trace of everything that ran up to that point. Invalid input
        (empty or over-long question, unknown strategy) raises.
        """
        self._ensure_open()
        cleaned = self._question(question)
        chosen = self._strategy(strategy, params)
        ctx = self._context(budget, cancellation)
        with self._lock.read():
            result = self._answer(cleaned, chosen, ctx)
        logger.info(
            "ask run=%s strategy=%s status=%s termination=%s llm_calls=%d latency_ms=%.1f",
            result.run_id,
            result.strategy,
            result.status.value,
            result.termination,
            result.usage.llm_calls,
            result.latency_ms,
        )
        for observer in self._observers:
            try:
                observer(result)
            except Exception:
                logger.exception("answer observer failed (run %s)", result.run_id)
        return result

    def _answer(self, question: str, strategy: Strategy, ctx: RunContext) -> AnswerResult:
        try:
            return strategy.answer(question, self.toolbox, ctx)
        except BudgetExceededError as exc:
            return finish(
                question,
                strategy.name,
                self.toolbox,
                ctx,
                status=AnswerStatus.ABSTAINED,
                reason=f"budget_exhausted:{exc.resource}",
                termination="budget_exhausted",
            )
        except OperationCancelledError:
            return finish(
                question,
                strategy.name,
                self.toolbox,
                ctx,
                status=AnswerStatus.ERROR,
                reason="cancelled",
                termination="cancelled",
            )
        except ProviderError as exc:
            return finish(
                question,
                strategy.name,
                self.toolbox,
                ctx,
                status=AnswerStatus.ERROR,
                reason=f"{type(exc).__name__}: {exc}",
                termination="provider_error",
            )

    # ------------------------------------------------------------------ inspection

    @property
    def manifest(self) -> IndexManifest:
        return self.toolbox.index.manifest

    def corpus_manifest(self) -> CorpusManifest:
        return self.toolbox.index.corpus_manifest()

    def clear_caches(self) -> None:
        """Drop the in-memory query-embedding cache."""
        embedder = self.toolbox.index.embedder
        if isinstance(embedder, CachedEmbedder):
            embedder.clear()

    # ------------------------------------------------------------------ lifecycle

    @property
    def closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise IndexStateError("the pipeline is closed")

    def close(self) -> None:
        """Release models, caches and the store. Safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        self.toolbox.generator.close()
        self.toolbox.index.close()

    def __enter__(self) -> RAGPipeline:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def _failure(source: str, error: Exception) -> IngestFailure:
    return IngestFailure(source=source, error_type=type(error).__name__, message=str(error))


def _build_chunker(config: PipelineConfig, tokenizer: Tokenizer, embedder: Embedder) -> Chunker:
    settings = config.chunking
    if settings.strategy == "fixed":
        return FixedChunker(tokenizer, settings.chunk_tokens, settings.overlap_tokens)
    if settings.strategy == "recursive":
        return RecursiveChunker(tokenizer, settings.chunk_tokens, settings.overlap_tokens)
    if settings.strategy == "markdown":
        return MarkdownChunker(tokenizer, settings.chunk_tokens, settings.overlap_tokens)
    return SemanticChunker(
        tokenizer,
        settings.chunk_tokens,
        settings.overlap_tokens,
        embedder,
        threshold=settings.semantic_threshold,
    )


def _build_dense(config: PipelineConfig, dimension: int) -> DenseIndex:
    if config.index.dense_backend == "numpy":
        return NumpyDenseIndex(dimension, max_vectors=config.limits.max_chunks)
    from ragforge.indexing.qdrant import QdrantDenseIndex, make_client

    settings = config.index.qdrant
    api_key = None
    if settings.api_key_env:
        api_key = os.environ.get(settings.api_key_env)
        if not api_key:
            raise ConfigError(f"environment variable {settings.api_key_env} is not set")
    client = make_client(path=settings.path, url=settings.url, api_key=api_key)
    return QdrantDenseIndex(client, settings.collection, dimension)
