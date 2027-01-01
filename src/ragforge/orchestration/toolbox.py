"""The toolbox strategies work with.

It bundles the components of one pipeline and is the single place where
budgets are charged and trace events are written for retrieval, reranking and
model calls. Strategies therefore cannot "forget" to account for a call.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

from ragforge.config.schema import PipelineConfig
from ragforge.contracts.errors import BudgetExceededError, StrategyError
from ragforge.contracts.generation import GenerationRequest, GenerationResponse
from ragforge.contracts.models import RetrievalResult, RetrievedChunk
from ragforge.contracts.protocols import (
    Filters,
    Generator,
    GraphStore,
    Reranker,
    Retriever,
    Tokenizer,
)
from ragforge.contracts.runtime import RunContext
from ragforge.grounding.support import SupportChecker
from ragforge.indexing.corpus import CorpusIndex
from ragforge.retrieval.context import AssembledContext, ContextAssembler
from ragforge.retrieval.fusion import fuse_hits


@dataclass
class Toolbox:
    config: PipelineConfig
    index: CorpusIndex
    tokenizer: Tokenizer
    retrievers: dict[str, Retriever]
    generator: Generator
    support: SupportChecker
    reranker: Reranker | None = None
    graph: GraphStore | None = None

    # ------------------------------------------------------------------ retrieval

    def search(
        self,
        query: str,
        ctx: RunContext,
        *,
        retriever: str = "hybrid",
        k: int | None = None,
        filters: Filters | None = None,
    ) -> RetrievalResult:
        """Run one retriever, charging the retrieval budget and tracing the hit ids."""
        engine = self.retrievers.get(retriever)
        if engine is None:
            known = ", ".join(sorted(self.retrievers))
            raise StrategyError(f"unknown retriever {retriever!r}; available: {known}")
        ctx.charge_retrieval()
        result = engine.retrieve(query, k or self.config.retrieval.top_k, filters)
        ctx.retrieved_tokens += sum(hit.chunk.token_count for hit in result.hits)
        ctx.add_timing("retrieval", result.elapsed_ms)
        data: dict[str, object] = {
            "retriever": retriever,
            "hits": len(result.hits),
            "chunk_ids": list(result.chunk_ids),
            "scores": [round(hit.score.value, 6) for hit in result.hits],
            "elapsed_ms": round(result.elapsed_ms, 3),
        }
        if ctx.record_content:
            data["query"] = query
        ctx.event("retrieve", retriever, **data)
        return result

    def search_many(
        self,
        queries: Sequence[str],
        ctx: RunContext,
        *,
        retriever: str = "hybrid",
        k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve for several queries and fuse the lists with RRF."""
        limit = k or self.config.retrieval.top_k
        if len(queries) == 1:
            return list(self.search(queries[0], ctx, retriever=retriever, k=limit).hits)
        lists = {
            f"q{position}": self.search(query, ctx, retriever=retriever, k=limit).hits
            for position, query in enumerate(queries)
        }
        fused = fuse_hits(
            lists, k=self.config.retrieval.rrf_k, retriever=f"{retriever}+multi", limit=limit
        )
        ctx.event("fuse", "multi-query-rrf", lists=len(lists), hits=len(fused))
        return fused

    def rerank(
        self,
        query: str,
        hits: Sequence[RetrievedChunk],
        ctx: RunContext,
        *,
        reranker: Reranker | None = None,
        top_n: int | None = None,
    ) -> list[RetrievedChunk]:
        engine = reranker or self.reranker
        if engine is None or not hits:
            return list(hits)
        ctx.check()
        started = time.perf_counter()
        candidates = list(hits)[: self.config.reranking.candidates]
        ranked = engine.rerank(query, candidates, top_n or self.config.retrieval.top_k)
        elapsed = (time.perf_counter() - started) * 1000.0
        ctx.rerank_calls += 1
        ctx.add_timing("reranking", elapsed)
        ctx.event(
            "rerank",
            engine.name,
            candidates=len(candidates),
            kept=len(ranked),
            chunk_ids=[hit.chunk.chunk_id for hit in ranked],
            elapsed_ms=round(elapsed, 3),
        )
        return ranked

    # ------------------------------------------------------------------ context

    def assembler(
        self, *, compress: bool | None = None, parent_expansion: bool | None = None
    ) -> ContextAssembler:
        """Context assembler from the config, optionally overriding two switches."""
        settings = self.config.context
        return ContextAssembler(
            self.tokenizer,
            max_tokens=settings.max_evidence_tokens,
            max_items=settings.max_evidence_items,
            redundancy_threshold=settings.redundancy_threshold,
            compress=settings.compress if compress is None else compress,
            parent_expansion=(
                settings.parent_expansion if parent_expansion is None else parent_expansion
            ),
            sections=self.index,
            injection_filter=settings.injection_filter,
        )

    def assemble(
        self,
        question: str,
        hits: Sequence[RetrievedChunk],
        ctx: RunContext,
        *,
        compress: bool | None = None,
        parent_expansion: bool | None = None,
    ) -> AssembledContext:
        started = time.perf_counter()
        context = self.assembler(compress=compress, parent_expansion=parent_expansion).assemble(
            question, hits
        )
        ctx.add_timing("context", (time.perf_counter() - started) * 1000.0)
        ctx.event(
            "assemble",
            "context",
            evidence=[item.chunk_id for item in context.evidence],
            tokens=context.token_count,
            dropped=dict(context.dropped),
            flagged={chunk_id: list(rules) for chunk_id, rules in context.flagged.items()},
        )
        return context

    # ------------------------------------------------------------------ generation

    def complete(self, request: GenerationRequest, ctx: RunContext) -> GenerationResponse:
        """Call the generator under the run budget and record usage.

        Prompt tokens are estimated with the pipeline tokenizer *before* the
        call so an over-budget or over-long prompt is rejected without cost;
        afterwards the provider's own counts are used when it reports them.
        """
        settings = self.config.generation
        request = request.model_copy(
            update={"temperature": settings.temperature, "seed": settings.seed}
        )
        estimate = self.tokenizer.count(request.system) + self.tokenizer.count(request.prompt)
        ctx.reserve_llm_call(estimate)
        window = self.generator.context_window
        if estimate + request.max_output_tokens > window:
            raise BudgetExceededError("context_window", window)
        started = time.perf_counter()
        response = self.generator.generate(request)
        elapsed = (time.perf_counter() - started) * 1000.0
        if response.prompt_tokens is not None and response.completion_tokens is not None:
            reported = True
            prompt_tokens, completion_tokens = response.prompt_tokens, response.completion_tokens
        else:
            reported = False
            prompt_tokens, completion_tokens = estimate, self.tokenizer.count(response.text)
        ctx.record_llm_call(prompt_tokens, completion_tokens, estimated=not reported)
        ctx.add_timing("generation", elapsed)
        data: dict[str, object] = {
            "model": response.model,
            "provider": self.generator.identity.provider,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tokens_estimated": not reported,
            "finish_reason": response.finish_reason,
            "elapsed_ms": round(elapsed, 3),
        }
        if ctx.record_content:
            data["prompt"] = request.prompt
            data["output"] = response.text
        ctx.event("generate", request.purpose.value, **data)
        return response
