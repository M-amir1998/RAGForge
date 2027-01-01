"""Single-retrieval strategies: naive (dense), BM25 baseline and hybrid (RRF)."""

from __future__ import annotations

from ragforge.contracts.models import AnswerResult, RetrievalResult
from ragforge.contracts.runtime import RunContext
from ragforge.orchestration.toolbox import Toolbox
from ragforge.strategies.common import NO_EVIDENCE, abstain, finish_draft, generate_draft


class SingleShotStrategy:
    """Retrieve once with one retriever, assemble the context once, generate once.

    The three registered variants differ only in the first-stage retriever,
    which is exactly the comparison the retrieval benchmark is about:

    * ``naive``  - dense top-k (the classic "embed, retrieve, generate" RAG);
    * ``bm25``   - lexical baseline;
    * ``hybrid`` - BM25 and dense retrieved independently and fused with RRF.
    """

    llm_steps: tuple[str, ...] = ("answer",)

    def __init__(self, name: str, retriever: str, description: str) -> None:
        self.name = name
        self.retriever = retriever
        self.description = description

    def retrieve(self, question: str, toolbox: Toolbox, ctx: RunContext) -> RetrievalResult:
        return toolbox.search(question, ctx, retriever=self.retriever)

    def answer(self, question: str, toolbox: Toolbox, ctx: RunContext) -> AnswerResult:
        result = self.retrieve(question, toolbox, ctx)
        context = toolbox.assemble(question, result.hits, ctx)
        if not context.evidence:
            return abstain(question, self.name, NO_EVIDENCE, toolbox, ctx)
        draft = generate_draft(question, context.evidence, toolbox, ctx)
        return finish_draft(question, self.name, draft, toolbox, ctx)


def naive() -> SingleShotStrategy:
    return SingleShotStrategy(
        "naive", "dense", "Dense top-k retrieval, one context, one generation call."
    )


def bm25() -> SingleShotStrategy:
    return SingleShotStrategy(
        "bm25", "bm25", "BM25 lexical baseline: one retrieval, one generation call."
    )


def hybrid() -> SingleShotStrategy:
    return SingleShotStrategy(
        "hybrid",
        "hybrid",
        "BM25 and dense retrieved independently, fused with Reciprocal Rank Fusion.",
    )
