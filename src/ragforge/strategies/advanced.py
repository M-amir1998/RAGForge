"""Advanced RAG: query transformation, hybrid retrieval, reranking and
context shaping (parent expansion or compression)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ragforge.contracts.models import AnswerResult, RetrievalResult
from ragforge.contracts.protocols import QueryTransformer, Reranker
from ragforge.contracts.runtime import RunContext
from ragforge.orchestration.toolbox import Toolbox
from ragforge.retrieval.rerank import LexicalReranker, MMRReranker
from ragforge.retrieval.transform import IdentityTransformer, KeywordRewriter, LLMQueryExpander
from ragforge.strategies.common import NO_EVIDENCE, abstain, as_result, finish_draft, generate_draft


class AdvancedParams(BaseModel):
    """Every stage can be switched off independently, which is how the
    component ablations in the benchmark are run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: "rule" is deterministic keyword rewriting; "llm" asks the generator.
    rewrite: Literal["none", "rule", "llm"] = "rule"
    variants: int = Field(default=2, ge=1, le=5)
    #: "configured" uses the pipeline's reranker, or the lexical one if none is set.
    rerank: Literal["configured", "lexical", "mmr", "none"] = "configured"
    parent_expansion: bool = True
    compress: bool = False


class AdvancedStrategy:
    name = "advanced"
    description = (
        "Query rewriting/multi-query, hybrid retrieval fused across queries, bounded "
        "reranking, then parent-section expansion or sentence compression."
    )

    def __init__(self, params: AdvancedParams | None = None) -> None:
        self.params = params or AdvancedParams()
        self.llm_steps: tuple[str, ...] = (
            ("rewrite", "answer") if self.params.rewrite == "llm" else ("answer",)
        )

    def _transformer(self, toolbox: Toolbox) -> QueryTransformer:
        if self.params.rewrite == "llm":
            return LLMQueryExpander(toolbox.complete, self.params.variants)
        if self.params.rewrite == "rule":
            return KeywordRewriter()
        return IdentityTransformer()

    def _reranker(self, toolbox: Toolbox) -> Reranker | None:
        choice = self.params.rerank
        if choice == "none":
            return None
        if choice == "mmr":
            return MMRReranker(toolbox.config.reranking.mmr_lambda)
        if choice == "configured" and toolbox.reranker is not None:
            return toolbox.reranker
        return LexicalReranker()

    def retrieve(self, question: str, toolbox: Toolbox, ctx: RunContext) -> RetrievalResult:
        queries = self._transformer(toolbox).transform(question, ctx)
        candidates = toolbox.search_many(
            queries, ctx, retriever="hybrid", k=toolbox.config.retrieval.candidate_k
        )
        reranker = self._reranker(toolbox)
        if reranker is None:
            ranked = candidates[: toolbox.config.retrieval.top_k]
        else:
            ranked = toolbox.rerank(question, candidates, ctx, reranker=reranker)
        return as_result(question, self.name, ranked)

    def answer(self, question: str, toolbox: Toolbox, ctx: RunContext) -> AnswerResult:
        result = self.retrieve(question, toolbox, ctx)
        context = toolbox.assemble(
            question,
            result.hits,
            ctx,
            compress=self.params.compress,
            parent_expansion=self.params.parent_expansion,
        )
        if not context.evidence:
            return abstain(question, self.name, NO_EVIDENCE, toolbox, ctx)
        draft = generate_draft(question, context.evidence, toolbox, ctx)
        return finish_draft(question, self.name, draft, toolbox, ctx)
