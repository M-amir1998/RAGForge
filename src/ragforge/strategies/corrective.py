"""Corrective RAG: grade the retrieval, correct it if needed, then answer or abstain.

Inspired by CRAG (Yan et al., 2024). Differences from the paper are listed in
``docs/research/references.md``; the main ones: the evaluator here is a
lexical signal or the generator itself instead of a fine-tuned T5 model, and
the corrective action is a query rewrite plus alternate retrieval over the
same corpus instead of a web search.
"""

from __future__ import annotations

from functools import partial
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ragforge.contracts.models import AnswerResult, QualitySignals, RetrievalResult, RetrievedChunk
from ragforge.contracts.protocols import QueryTransformer
from ragforge.contracts.runtime import RunContext
from ragforge.grounding.grading import (
    GradeReport,
    LexicalRetrievalGrader,
    LLMRetrievalGrader,
    RetrievalGrade,
    RetrievalGrader,
)
from ragforge.orchestration.toolbox import Toolbox
from ragforge.retrieval.context import AssembledContext
from ragforge.retrieval.fusion import fuse_hits
from ragforge.retrieval.transform import KeywordRewriter, LLMQueryExpander
from ragforge.strategies.common import abstain, as_result, finish_draft, generate_draft

INSUFFICIENT_RETRIEVAL = "insufficient_retrieval"


class CorrectiveParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    #: "lexical" is a transparent term-coverage signal; "llm" asks the generator.
    grader: Literal["lexical", "llm"] = "lexical"
    rewrite: Literal["rule", "llm"] = "rule"
    #: Upper bound on rewrite-and-retrieve rounds.
    max_corrections: int = Field(default=1, ge=0, le=3)
    #: Set to false for the ablation: grade is recorded but never acted on.
    correct: bool = True
    #: Abstain without a generation call when evidence stays insufficient.
    abstain_when_insufficient: bool = True


class CorrectiveStrategy:
    """Control flow::

    retrieve(hybrid) -> grade
      sufficient            -> answer
      partial/insufficient  -> rewrite -> retrieve(bm25 + dense) -> fuse
                               with the first result -> grade again
                               (at most max_corrections times)
      still insufficient    -> abstain (or answer, if configured)
      still partial         -> answer from sentence-compressed evidence
    """

    name = "corrective"
    description = (
        "Grades retrieval sufficiency; on a weak grade rewrites the query and retrieves "
        "again with other retrievers, then answers or abstains."
    )

    def __init__(self, params: CorrectiveParams | None = None) -> None:
        self.params = params or CorrectiveParams()
        steps = ["answer"]
        if self.params.grader == "llm":
            steps.insert(0, "grade")
        if self.params.rewrite == "llm" and self.params.correct:
            steps.insert(-1, "rewrite")
        self.llm_steps: tuple[str, ...] = tuple(steps)

    def _grader(self, toolbox: Toolbox, ctx: RunContext) -> RetrievalGrader:
        if self.params.grader == "llm":
            return LLMRetrievalGrader(
                partial(toolbox.complete, ctx=ctx), toolbox.generator.identity.model
            )
        return LexicalRetrievalGrader()

    def _rewriter(self, toolbox: Toolbox) -> QueryTransformer:
        if self.params.rewrite == "llm":
            return LLMQueryExpander(toolbox.complete, variants=1)
        return KeywordRewriter()

    def _grade(
        self,
        question: str,
        hits: list[RetrievedChunk],
        grader: RetrievalGrader,
        toolbox: Toolbox,
        ctx: RunContext,
        round_number: int,
    ) -> tuple[AssembledContext, GradeReport]:
        context = toolbox.assemble(question, hits, ctx)
        report = grader.grade(question, context.evidence)
        ctx.event(
            "decide",
            "retrieval-grade",
            round=round_number,
            grade=report.grade.value,
            score=report.score,
            method=report.method,
        )
        return context, report

    def _run(
        self, question: str, toolbox: Toolbox, ctx: RunContext
    ) -> tuple[list[RetrievedChunk], AssembledContext, GradeReport]:
        top_k = toolbox.config.retrieval.top_k
        grader = self._grader(toolbox, ctx)
        hits = list(toolbox.search(question, ctx, retriever="hybrid", k=top_k).hits)
        context, report = self._grade(question, hits, grader, toolbox, ctx, 0)
        if not self.params.correct:
            return hits, context, report
        rewriter = self._rewriter(toolbox)
        for round_number in range(1, self.params.max_corrections + 1):
            if report.grade is RetrievalGrade.SUFFICIENT:
                break
            queries = rewriter.transform(question, ctx)
            rewritten = queries[-1]
            ctx.event(
                "decide",
                "corrective-action",
                round=round_number,
                action="rewrite+alternate-retrieval",
                rewritten=rewritten != question,
                rewriter=rewriter.name,
            )
            depth = toolbox.config.retrieval.candidate_k
            lexical = toolbox.search(rewritten, ctx, retriever="bm25", k=depth).hits
            dense = toolbox.search(rewritten, ctx, retriever="dense", k=depth).hits
            hits = fuse_hits(
                {"first": hits, "bm25": lexical, "dense": dense},
                k=toolbox.config.retrieval.rrf_k,
                retriever="corrective",
                limit=top_k,
            )
            context, report = self._grade(question, hits, grader, toolbox, ctx, round_number)
        return hits, context, report

    def retrieve(self, question: str, toolbox: Toolbox, ctx: RunContext) -> RetrievalResult:
        hits, _, _ = self._run(question, toolbox, ctx)
        return as_result(question, self.name, hits)

    def answer(self, question: str, toolbox: Toolbox, ctx: RunContext) -> AnswerResult:
        hits, context, report = self._run(question, toolbox, ctx)
        grade = f"{report.grade.value} ({report.method})"
        insufficient = report.grade is RetrievalGrade.INSUFFICIENT
        if not context.evidence or (
            insufficient and self.params.correct and self.params.abstain_when_insufficient
        ):
            ctx.event("decide", "abstain", grade=report.grade.value)
            return abstain(
                question,
                self.name,
                INSUFFICIENT_RETRIEVAL,
                toolbox,
                ctx,
                evidence=context.evidence,
                quality=QualitySignals(retrieval_grade=grade),
            )
        if report.grade is RetrievalGrade.PARTIAL and self.params.correct:
            # Knowledge refinement: keep only the sentences related to the question.
            context = toolbox.assemble(question, hits, ctx, compress=True)
        draft = generate_draft(question, context.evidence, toolbox, ctx)
        return finish_draft(question, self.name, draft, toolbox, ctx, retrieval_grade=grade)
