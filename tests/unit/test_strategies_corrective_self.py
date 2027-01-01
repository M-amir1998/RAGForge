"""Distinct control flow of the corrective and self-evaluating strategies."""

from __future__ import annotations

import pytest

from ragforge import AnswerStatus, Budget, RAGPipeline
from ragforge.contracts.generation import GenerationRequest, GenerationResponse
from ragforge.contracts.models import Evidence, SourceSpan
from ragforge.grounding.grading import LexicalRetrievalGrader, LLMRetrievalGrader, RetrievalGrade
from ragforge.strategies import create_strategy
from tests.helpers import ScriptedGenerator

ANSWERABLE = "How many times does the Gateway retry a failed upstream request?"
UNANSWERABLE = "Which cloud provider hosts the Helios platform?"
GOOD = "The Gateway retries a failed upstream request up to 3 times [E1]."


def steps(result: object) -> list[str]:
    return [f"{event.kind}:{event.name}" for event in result.trace]  # type: ignore[attr-defined]


def grades(result: object) -> list[str]:
    return [e.data["grade"] for e in result.trace if e.name == "retrieval-grade"]  # type: ignore[attr-defined]


def evidence(text: str) -> Evidence:
    return Evidence(
        label="E1",
        chunk_id="c",
        document_id="d",
        source="d.md",
        text=text,
        span=SourceSpan(start=0, end=len(text)),
    )


# --------------------------------------------------------------------------- graders


def test_lexical_grader_thresholds() -> None:
    grader = LexicalRetrievalGrader(sufficient=0.75, partial=0.5)
    question = "gateway retry backoff policy"
    full = grader.grade(question, [evidence("gateway retry uses backoff by policy")])
    assert (full.grade, full.score) == (RetrievalGrade.SUFFICIENT, 1.0)
    split = grader.grade(question, [evidence("gateway retry"), evidence("ledger backoff")])
    assert (split.grade, split.score) == (RetrievalGrade.PARTIAL, 0.5)
    weak = grader.grade(question, [evidence("the gateway exists")])
    assert weak.grade is RetrievalGrade.INSUFFICIENT
    assert grader.grade(question, []).grade is RetrievalGrade.INSUFFICIENT
    assert grader.grade("the of and", [evidence("anything")]).grade is RetrievalGrade.INSUFFICIENT
    assert full.method == "lexical-coverage-v1"
    with pytest.raises(ValueError, match="thresholds"):
        LexicalRetrievalGrader(sufficient=0.3, partial=0.6)


def test_lexical_grader_documented_failure_modes() -> None:
    """It cannot tell repeated question words from an actual answer."""
    grader = LexicalRetrievalGrader()
    echo = evidence("Nobody knows which cloud provider hosts the Helios platform.")
    assert grader.grade(UNANSWERABLE, [echo]).grade is RetrievalGrade.SUFFICIENT
    paraphrase = evidence("The entry point makes three attempts before giving up.")
    assert grader.grade(ANSWERABLE, [paraphrase]).grade is RetrievalGrade.INSUFFICIENT


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("SUFFICIENT", RetrievalGrade.SUFFICIENT),
        ("insufficient.", RetrievalGrade.INSUFFICIENT),
        ("Verdict: PARTIAL", RetrievalGrade.PARTIAL),
        ("I cannot decide", RetrievalGrade.PARTIAL),
        ("", RetrievalGrade.PARTIAL),
    ],
)
def test_llm_grader_parses_verdicts_and_defaults_to_partial(
    reply: str, expected: RetrievalGrade
) -> None:
    seen: list[GenerationRequest] = []

    def complete(request: GenerationRequest) -> GenerationResponse:
        seen.append(request)
        return GenerationResponse(text=reply, model="m")

    grader = LLMRetrievalGrader(complete, "judge")
    assert grader.grade("q", [evidence("text")]).grade is expected
    assert seen[0].purpose.value == "grade"
    assert grader.method == "llm-grader:judge"
    assert grader.grade("q", []).grade is RetrievalGrade.INSUFFICIENT
    assert len(seen) == 1  # no call without evidence


# --------------------------------------------------------------------------- corrective


def test_sufficient_retrieval_is_answered_without_correction(pipeline: RAGPipeline) -> None:
    result = pipeline.ask(ANSWERABLE, strategy="corrective")
    assert steps(result) == [
        "retrieve:hybrid",
        "assemble:context",
        "decide:retrieval-grade",
        "generate:answer",
        "validate:citations",
        "terminate:completed",
    ]
    assert grades(result) == ["sufficient"]
    assert result.status is AnswerStatus.ANSWERED
    assert result.quality.retrieval_grade == "sufficient (lexical-coverage-v1)"


def test_weak_retrieval_triggers_rewrite_and_alternate_retrievers_then_abstains(
    pipeline: RAGPipeline,
) -> None:
    result = pipeline.ask(UNANSWERABLE, strategy="corrective")
    assert steps(result) == [
        "retrieve:hybrid",
        "assemble:context",
        "decide:retrieval-grade",
        "transform:rule-keywords",
        "decide:corrective-action",
        "retrieve:bm25",
        "retrieve:dense",
        "assemble:context",
        "decide:retrieval-grade",
        "decide:abstain",
        "terminate:completed",
    ]
    assert (result.status, result.reason) == (AnswerStatus.ABSTAINED, "insufficient_retrieval")
    assert result.usage.llm_calls == 0  # abstaining costs no generation call
    assert result.usage.retrieval_calls == 3
    assert result.quality.retrieval_grade is not None
    action = next(e for e in result.trace if e.name == "corrective-action")
    assert action.data["round"] == 1
    assert action.data["rewriter"] == "rule-keywords"


def test_model_grader_drives_the_correction_loop(pipeline: RAGPipeline) -> None:
    generator = ScriptedGenerator({"grade": ["INSUFFICIENT", "SUFFICIENT"], "answer": GOOD})
    pipeline.toolbox.generator = generator
    result = pipeline.ask(ANSWERABLE, strategy="corrective", params={"grader": "llm"})
    assert generator.purposes() == ["grade", "grade", "answer"]
    assert grades(result) == ["insufficient", "sufficient"]
    assert result.status is AnswerStatus.ANSWERED
    assert result.usage.llm_calls == 3
    assert result.quality.retrieval_grade == "sufficient (llm-grader:scripted)"


def test_corrections_are_bounded(pipeline: RAGPipeline) -> None:
    generator = ScriptedGenerator({"grade": "INSUFFICIENT", "answer": GOOD})
    pipeline.toolbox.generator = generator
    result = pipeline.ask(
        ANSWERABLE, strategy="corrective", params={"grader": "llm", "max_corrections": 2}
    )
    assert generator.purposes() == ["grade", "grade", "grade"]  # 1 + max_corrections, no answer
    assert result.status is AnswerStatus.ABSTAINED
    assert sum(1 for step in steps(result) if step == "decide:corrective-action") == 2
    none = pipeline.ask(
        ANSWERABLE, strategy="corrective", params={"grader": "llm", "max_corrections": 0}
    )
    assert "decide:corrective-action" not in steps(none)


def test_partial_grade_answers_from_compressed_evidence(pipeline: RAGPipeline) -> None:
    generator = ScriptedGenerator({"grade": "PARTIAL", "answer": GOOD})
    pipeline.toolbox.generator = generator
    result = pipeline.ask(ANSWERABLE, strategy="corrective", params={"grader": "llm"})
    assert grades(result) == ["partial", "partial"]
    assert result.status is AnswerStatus.ANSWERED
    assert steps(result).count("assemble:context") == 3  # two gradings + refinement
    assert result.quality.retrieval_grade == "partial (llm-grader:scripted)"


def test_llm_rewrite_and_answer_when_insufficient_option(pipeline: RAGPipeline) -> None:
    generator = ScriptedGenerator(
        {"grade": "INSUFFICIENT", "rewrite": "gateway retry count", "answer": GOOD}
    )
    pipeline.toolbox.generator = generator
    result = pipeline.ask(
        ANSWERABLE,
        strategy="corrective",
        params={"grader": "llm", "rewrite": "llm", "abstain_when_insufficient": False},
    )
    assert generator.purposes() == ["grade", "rewrite", "grade", "answer"]
    assert result.status is AnswerStatus.ANSWERED
    assert create_strategy("corrective", {"grader": "llm", "rewrite": "llm"}).llm_steps == (
        "grade",
        "rewrite",
        "answer",
    )


def test_ablation_records_the_grade_but_never_corrects(pipeline: RAGPipeline) -> None:
    result = pipeline.ask(UNANSWERABLE, strategy="corrective", params={"correct": False})
    assert grades(result) == ["insufficient"]
    assert "decide:corrective-action" not in steps(result)
    assert result.usage.retrieval_calls == 1
    assert result.usage.llm_calls == 1  # falls through to the generator like plain hybrid


def test_corrective_respects_the_retrieval_budget(pipeline: RAGPipeline) -> None:
    result = pipeline.ask(UNANSWERABLE, strategy="corrective", budget=Budget(max_retrieval_calls=2))
    assert result.reason == "budget_exhausted:retrieval_calls"
    assert result.usage.retrieval_calls == 2


# --------------------------------------------------------------------------- self-evaluating

BAD = "The moon is made of green cheese and orbits Saturn [E1]."


def test_supported_draft_is_accepted_without_revision(pipeline: RAGPipeline) -> None:
    generator = ScriptedGenerator({"answer": GOOD})
    pipeline.toolbox.generator = generator
    result = pipeline.ask(ANSWERABLE, strategy="self-eval")
    assert steps(result) == [
        "retrieve:hybrid",
        "assemble:context",
        "generate:answer",
        "decide:support-check",
        "validate:citations",
        "terminate:completed",
    ]
    assert generator.purposes() == ["answer"]
    assert result.status is AnswerStatus.ANSWERED
    assert result.quality.support_score == 1.0


def test_unsupported_sentence_triggers_a_revision(pipeline: RAGPipeline) -> None:
    generator = ScriptedGenerator({"answer": f"{GOOD} {BAD}", "revise": GOOD})
    pipeline.toolbox.generator = generator
    result = pipeline.ask(ANSWERABLE, strategy="self-eval")
    assert generator.purposes() == ["answer", "revise"]
    revise_prompt = generator.requests[1].prompt
    assert "Unsupported sentences:\n- The moon is made of green cheese" in revise_prompt
    assert "Draft answer:" in revise_prompt
    checks = [e.data for e in result.trace if e.name == "support-check"]
    assert [(c["round"], c["accepted"]) for c in checks] == [(0, False), (1, True)]
    assert checks[0]["unsupported"] == 1
    assert result.status is AnswerStatus.ANSWERED
    assert "cheese" not in result.answer


def test_failed_revision_prunes_unsupported_sentences(pipeline: RAGPipeline) -> None:
    generator = ScriptedGenerator({"answer": f"{GOOD} {BAD}", "revise": f"{GOOD} {BAD}"})
    pipeline.toolbox.generator = generator
    result = pipeline.ask(ANSWERABLE, strategy="self-eval")
    assert generator.purposes() == ["answer", "revise"]  # max_revisions defaults to 1
    assert "decide:prune-unsupported" in steps(result)
    assert (result.status, result.reason) == (AnswerStatus.PARTIAL, "unsupported_claims_removed")
    assert result.answer == "The Gateway retries a failed upstream request up to 3 times. [E1]"
    assert result.citations
    assert result.quality.support_score == 1.0


def test_fully_unsupported_answer_is_withheld(pipeline: RAGPipeline) -> None:
    generator = ScriptedGenerator({"answer": BAD, "revise": BAD})
    pipeline.toolbox.generator = generator
    result = pipeline.ask(ANSWERABLE, strategy="self-eval")
    assert (result.status, result.reason) == (AnswerStatus.ABSTAINED, "unsupported_answer")
    assert result.answer == ""
    assert result.evidence


def test_revision_budget_and_ablation(pipeline: RAGPipeline) -> None:
    generator = ScriptedGenerator({"answer": f"{GOOD} {BAD}", "revise": GOOD})
    pipeline.toolbox.generator = generator
    no_revision = pipeline.ask(ANSWERABLE, strategy="self-eval", params={"max_revisions": 0})
    assert generator.purposes() == ["answer"]
    assert no_revision.reason == "unsupported_claims_removed"

    generator.requests.clear()
    out_of_budget = pipeline.ask(ANSWERABLE, strategy="self-eval", budget=Budget(max_llm_calls=1))
    assert generator.purposes() == ["answer"]
    assert "decide:revision-skipped" in steps(out_of_budget)
    assert out_of_budget.status is AnswerStatus.PARTIAL

    generator.requests.clear()
    unchecked = pipeline.ask(ANSWERABLE, strategy="self-eval", params={"check": False})
    assert "decide:support-check" not in steps(unchecked)
    assert "cheese" in unchecked.answer  # the ablation shows what the check removes

    lenient = pipeline.ask(ANSWERABLE, strategy="self-eval", params={"min_support": 0.5})
    assert lenient.status is AnswerStatus.ANSWERED
    assert "cheese" in lenient.answer


def test_model_critic_is_used_when_configured(pipeline: RAGPipeline) -> None:
    generator = ScriptedGenerator(
        {
            "answer": f"{GOOD} {BAD}",
            "verify": ["1: SUPPORTED\n2: UNSUPPORTED", "1: SUPPORTED"],
            "revise": GOOD,
        }
    )
    pipeline.toolbox.generator = generator
    result = pipeline.ask(ANSWERABLE, strategy="self-eval", params={"verifier": "llm"})
    assert generator.purposes() == ["answer", "verify", "revise", "verify"]  # no repeated check
    assert result.status is AnswerStatus.ANSWERED
    assert result.quality.support_method == "llm-judge:scripted"
    assert create_strategy("self-eval", {"verifier": "llm"}).llm_steps == (
        "answer",
        "verify",
        "revise",
    )


def test_abstaining_draft_or_revision_ends_the_run(pipeline: RAGPipeline) -> None:
    pipeline.toolbox.generator = ScriptedGenerator({"answer": "INSUFFICIENT_EVIDENCE"})
    first = pipeline.ask(ANSWERABLE, strategy="self-eval")
    assert (first.status, first.reason) == (AnswerStatus.ABSTAINED, "insufficient_evidence")
    assert "decide:support-check" not in steps(first)
    pipeline.toolbox.generator = ScriptedGenerator(
        {"answer": BAD, "revise": "INSUFFICIENT_EVIDENCE"}
    )
    second = pipeline.ask(ANSWERABLE, strategy="self-eval")
    assert (second.status, second.reason) == (AnswerStatus.ABSTAINED, "insufficient_evidence")
