"""Self-evaluating RAG: draft, check support, revise or abstain.

This is an *orchestration* inspired by Self-RAG (Asai et al., 2023). Self-RAG
trains a model to emit reflection tokens that decide when to retrieve and
that critique its own output. Nothing of that kind is trained or loaded here:
the checks are separate steps run around an ordinary generator, using either
a lexical support heuristic or an extra model call as the critic.
"""

from __future__ import annotations

from functools import partial
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ragforge.contracts.generation import GenerationPurpose
from ragforge.contracts.models import AnswerResult, RetrievalResult
from ragforge.contracts.runtime import RunContext
from ragforge.generation.prompts import REVISE_SYSTEM, revise_prompt
from ragforge.grounding.citations import parse_answer
from ragforge.grounding.support import (
    LexicalSupportChecker,
    LLMSupportChecker,
    SupportChecker,
    SupportReport,
    answer_sentences,
)
from ragforge.orchestration.toolbox import Toolbox
from ragforge.strategies.common import NO_EVIDENCE, Draft, abstain, finish_draft, generate_draft

UNSUPPORTED_ANSWER = "unsupported_answer"
UNSUPPORTED_REMOVED = "unsupported_claims_removed"


class SelfEvalParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    #: "lexical" is a term-overlap heuristic; "llm" uses the generator as critic.
    verifier: Literal["lexical", "llm"] = "lexical"
    #: Share of answer sentences that must be supported to accept a draft.
    min_support: float = Field(default=1.0, ge=0.0, le=1.0)
    max_revisions: int = Field(default=1, ge=0, le=3)
    #: Set to false for the ablation: the draft is returned unchecked.
    check: bool = True


class SelfEvaluatingStrategy:
    """Control flow::

    retrieve(hybrid) -> draft -> check support of every sentence
      supported enough        -> answer
      otherwise               -> revise with the unsupported sentences
                                 listed (at most max_revisions times)
      still not supported     -> delete unsupported sentences; answer is
                                 PARTIAL if something cited remains,
                                 otherwise abstain
    """

    name = "self-eval"
    description = (
        "Drafts an answer, checks each sentence against the evidence, then revises, "
        "prunes unsupported sentences or abstains (Self-RAG-inspired orchestration)."
    )

    def __init__(self, params: SelfEvalParams | None = None) -> None:
        self.params = params or SelfEvalParams()
        steps = ["answer"]
        if self.params.check:
            if self.params.verifier == "llm":
                steps.append("verify")
            if self.params.max_revisions:
                steps.append("revise")
        self.llm_steps: tuple[str, ...] = tuple(steps)

    def _checker(self, toolbox: Toolbox, ctx: RunContext) -> SupportChecker:
        if self.params.verifier == "llm":
            return LLMSupportChecker(
                partial(toolbox.complete, ctx=ctx), toolbox.generator.identity.model
            )
        return LexicalSupportChecker()

    def retrieve(self, question: str, toolbox: Toolbox, ctx: RunContext) -> RetrievalResult:
        return toolbox.search(question, ctx, retriever="hybrid")

    def _check(
        self, draft: Draft, checker: SupportChecker, ctx: RunContext, round_number: int
    ) -> SupportReport:
        report = checker.check(draft.parsed.text, draft.evidence)
        ctx.event(
            "decide",
            "support-check",
            round=round_number,
            score=round(report.score, 4),
            sentences=report.sentences,
            unsupported=len(report.unsupported),
            method=report.method,
            accepted=report.score >= self.params.min_support,
        )
        return report

    def answer(self, question: str, toolbox: Toolbox, ctx: RunContext) -> AnswerResult:
        result = self.retrieve(question, toolbox, ctx)
        context = toolbox.assemble(question, result.hits, ctx)
        if not context.evidence:
            return abstain(question, self.name, NO_EVIDENCE, toolbox, ctx)
        draft = generate_draft(question, context.evidence, toolbox, ctx)
        if not self.params.check or draft.parsed.abstained:
            return finish_draft(question, self.name, draft, toolbox, ctx)

        checker = self._checker(toolbox, ctx)
        report = self._check(draft, checker, ctx, 0)
        revisions = 0
        while report.score < self.params.min_support and revisions < self.params.max_revisions:
            if not ctx.can_call_llm():
                ctx.event("decide", "revision-skipped", reason="budget")
                break
            revisions += 1
            draft = generate_draft(
                question,
                draft.evidence,
                toolbox,
                ctx,
                purpose=GenerationPurpose.REVISE,
                system=REVISE_SYSTEM,
                prompt=revise_prompt(
                    question, draft.parsed.text, report.unsupported, draft.evidence
                ),
            )
            if draft.parsed.abstained:
                return finish_draft(question, self.name, draft, toolbox, ctx)
            report = self._check(draft, checker, ctx, revisions)

        if report.score >= self.params.min_support:
            return finish_draft(question, self.name, draft, toolbox, ctx, support_report=report)

        pruned = self._prune(draft, report)
        ctx.event(
            "decide",
            "prune-unsupported",
            removed=len(report.unsupported),
            remaining=bool(pruned.parsed.references),
        )
        if not pruned.parsed.references:
            return abstain(
                question, self.name, UNSUPPORTED_ANSWER, toolbox, ctx, evidence=draft.evidence
            )
        return finish_draft(
            question,
            self.name,
            pruned,
            toolbox,
            ctx,
            support=LexicalSupportChecker(),
            partial_reason=UNSUPPORTED_REMOVED,
        )

    @staticmethod
    def _prune(draft: Draft, report: SupportReport) -> Draft:
        """Rebuild the answer from the sentences that passed the check."""
        rejected = set(report.unsupported)
        kept = [
            f"{sentence} {''.join(f'[{label}]' for label in labels)}".strip()
            for sentence, labels in answer_sentences(draft.parsed.text)
            if sentence not in rejected
        ]
        return Draft(parsed=parse_answer(" ".join(kept), draft.evidence), evidence=draft.evidence)
