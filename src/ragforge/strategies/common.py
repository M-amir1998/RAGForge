"""Building blocks shared by all strategies: drafting and finalizing answers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ragforge.contracts.generation import GenerationPurpose, GenerationRequest
from ragforge.contracts.models import (
    AnswerResult,
    AnswerStatus,
    Citation,
    Evidence,
    QualitySignals,
    RetrievalResult,
    RetrievedChunk,
)
from ragforge.contracts.runtime import RunContext
from ragforge.generation.prompts import ANSWER_SYSTEM, answer_prompt
from ragforge.grounding.citations import (
    CitationIntegrityValidator,
    ParsedAnswer,
    build_citations,
    parse_answer,
)
from ragforge.grounding.support import SupportChecker, SupportReport
from ragforge.orchestration.toolbox import Toolbox

#: Reasons used in ``AnswerResult.reason`` when a run does not fully answer.
NO_EVIDENCE = "no_evidence"
INSUFFICIENT_EVIDENCE = "insufficient_evidence"
UNCITED = "answer_without_citations"


@dataclass(frozen=True)
class Draft:
    """A parsed model answer together with the evidence it was generated from."""

    parsed: ParsedAnswer
    evidence: tuple[Evidence, ...]


def as_result(query: str, retriever: str, hits: Sequence[RetrievedChunk]) -> RetrievalResult:
    """Wrap hits as a result with ranks renumbered from 1."""
    renumbered = tuple(
        hit if hit.rank == rank else hit.model_copy(update={"rank": rank})
        for rank, hit in enumerate(hits, start=1)
    )
    return RetrievalResult(query=query, retriever=retriever, hits=renumbered)


def generate_draft(
    question: str,
    evidence: Sequence[Evidence],
    toolbox: Toolbox,
    ctx: RunContext,
    *,
    purpose: GenerationPurpose = GenerationPurpose.ANSWER,
    system: str = ANSWER_SYSTEM,
    prompt: str | None = None,
) -> Draft:
    """One grounded generation call over the given evidence."""
    response = toolbox.complete(
        GenerationRequest(
            purpose=purpose,
            system=system,
            prompt=prompt if prompt is not None else answer_prompt(question, evidence),
            question=question,
            evidence=tuple(evidence),
            max_output_tokens=toolbox.config.generation.max_output_tokens,
        ),
        ctx,
    )
    return Draft(parsed=parse_answer(response.text, evidence), evidence=tuple(evidence))


def finish(
    question: str,
    strategy: str,
    toolbox: Toolbox,
    ctx: RunContext,
    *,
    answer: str = "",
    status: AnswerStatus,
    reason: str | None = None,
    evidence: Sequence[Evidence] = (),
    quality: QualitySignals | None = None,
    citations: tuple[Citation, ...] = (),
    termination: str = "completed",
) -> AnswerResult:
    """Build the final result and record the terminating trace event."""
    ctx.event("terminate", termination, status=status.value, reason=reason)
    return AnswerResult(
        question=question,
        answer=answer[: toolbox.config.limits.max_answer_chars],
        status=status,
        reason=reason,
        strategy=strategy,
        citations=citations,
        evidence=tuple(evidence),
        quality=quality or QualitySignals(),
        usage=ctx.usage(),
        latency_ms=ctx.elapsed_ms(),
        timings_ms=dict(ctx.timings_ms),
        termination=termination,
        run_id=ctx.run_id,
        trace=tuple(ctx.events),
    )


def abstain(
    question: str,
    strategy: str,
    reason: str,
    toolbox: Toolbox,
    ctx: RunContext,
    *,
    evidence: Sequence[Evidence] = (),
    quality: QualitySignals | None = None,
    termination: str = "completed",
) -> AnswerResult:
    return finish(
        question,
        strategy,
        toolbox,
        ctx,
        status=AnswerStatus.ABSTAINED,
        reason=reason,
        evidence=evidence,
        quality=quality,
        termination=termination,
    )


def finish_draft(
    question: str,
    strategy: str,
    draft: Draft,
    toolbox: Toolbox,
    ctx: RunContext,
    *,
    support: SupportChecker | None = None,
    support_report: SupportReport | None = None,
    retrieval_grade: str | None = None,
    termination: str = "completed",
    partial_reason: str | None = None,
) -> AnswerResult:
    """Validate citations, measure support and turn a draft into a result.

    * The model abstained -> ``ABSTAINED``.
    * It answered without any valid citation -> ``PARTIAL`` (an uncited answer
      is never reported as grounded).
    * ``partial_reason`` forces ``PARTIAL`` for runs that answered but hit a
      limit or failed a check.

    Pass ``support_report`` when the strategy has already checked this exact
    draft, so the check (possibly a model call) is not repeated.
    """
    parsed = draft.parsed
    if parsed.abstained:
        return abstain(
            question,
            strategy,
            INSUFFICIENT_EVIDENCE,
            toolbox,
            ctx,
            evidence=draft.evidence,
            quality=QualitySignals(retrieval_grade=retrieval_grade),
            termination=termination,
        )
    index_version = toolbox.index.manifest.content_version
    citations = build_citations(parsed, draft.evidence, index_version)
    report = CitationIntegrityValidator(index_version).validate(citations, draft.evidence)
    issues = [
        *report.issues,
        *(f"{label}: label not in evidence" for label in parsed.unknown_labels),
    ]
    if support_report is None:
        support_report = (support or toolbox.support).check(parsed.text, draft.evidence)
    quality = QualitySignals(
        citation_integrity=not issues,
        citation_issues=tuple(issues),
        support_score=support_report.score,
        support_method=support_report.method,
        unsupported_sentences=support_report.unsupported,
        retrieval_grade=retrieval_grade,
    )
    ctx.event(
        "validate",
        "citations",
        citations=len(citations),
        integrity=not issues,
        support_score=round(support_report.score, 4),
        support_method=support_report.method,
    )
    if not citations:
        status, reason = AnswerStatus.PARTIAL, UNCITED
    elif partial_reason is not None:
        status, reason = AnswerStatus.PARTIAL, partial_reason
    else:
        status, reason = AnswerStatus.ANSWERED, None
    return finish(
        question,
        strategy,
        toolbox,
        ctx,
        answer=parsed.text,
        status=status,
        reason=reason,
        evidence=draft.evidence,
        quality=quality,
        citations=citations,
        termination=termination,
    )
