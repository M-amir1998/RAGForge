"""Retrieval sufficiency grading: is the retrieved evidence enough to answer?

Two graders with the same interface:

* :class:`LexicalRetrievalGrader` - a transparent signal computed from term
  overlap. No model call, fully reproducible.
* :class:`LLMRetrievalGrader` - asks the generator for a one-word verdict.

Both are heuristics. The lexical grader is known to be wrong in two ways: it
grades evidence as sufficient when it merely repeats the question's words
without containing the answer, and as insufficient when the answer is
expressed in different words. Results always carry the grader's ``method`` so
reports can tell the two apart.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from ragforge.contracts.generation import GenerationPurpose, GenerationRequest, GenerationResponse
from ragforge.contracts.models import Evidence
from ragforge.generation.prompts import GRADE_SYSTEM, grade_prompt
from ragforge.text.tokenize import lexical_terms

_VERDICT = re.compile(r"\b(INSUFFICIENT|SUFFICIENT|PARTIAL)\b", re.IGNORECASE)


class RetrievalGrade(StrEnum):
    SUFFICIENT = "sufficient"
    PARTIAL = "partial"
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True)
class GradeReport:
    grade: RetrievalGrade
    #: Grader-specific number in [0, 1] (lexical: best coverage), or None.
    score: float | None
    method: str


class RetrievalGrader(Protocol):
    method: str
    uses_llm: bool

    def grade(self, question: str, evidence: Sequence[Evidence]) -> GradeReport: ...


class LexicalRetrievalGrader:
    """Grades by how many distinct question terms the evidence contains.

    ``best`` is the largest share of question terms found in a single passage
    and ``union`` the share found across all passages.

    * sufficient: one passage covers at least ``sufficient`` of the terms;
    * partial: the passages together cover at least ``partial``;
    * insufficient: otherwise (including no evidence or no question terms).

    The reported score is ``best``.
    """

    method = "lexical-coverage-v1"
    uses_llm = False

    def __init__(self, sufficient: float = 0.75, partial: float = 0.5) -> None:
        if not 0.0 <= partial <= sufficient <= 1.0:
            raise ValueError("thresholds must satisfy 0 <= partial <= sufficient <= 1")
        self.sufficient = sufficient
        self.partial = partial

    def grade(self, question: str, evidence: Sequence[Evidence]) -> GradeReport:
        wanted = set(lexical_terms(question))
        if not wanted or not evidence:
            return GradeReport(RetrievalGrade.INSUFFICIENT, 0.0, self.method)
        covered: set[str] = set()
        best = 0.0
        for item in evidence:
            found = wanted & set(lexical_terms(item.text))
            covered |= found
            best = max(best, len(found) / len(wanted))
        union = len(covered) / len(wanted)
        if best >= self.sufficient:
            grade = RetrievalGrade.SUFFICIENT
        elif union >= self.partial:
            grade = RetrievalGrade.PARTIAL
        else:
            grade = RetrievalGrade.INSUFFICIENT
        return GradeReport(grade, best, self.method)


class LLMRetrievalGrader:
    """One-word verdict from the generator.

    A reply without a recognizable verdict is treated as ``partial``, which
    triggers the corrective path instead of silently accepting or rejecting
    the evidence.
    """

    uses_llm = True

    def __init__(
        self, complete: Callable[[GenerationRequest], GenerationResponse], model: str
    ) -> None:
        self._complete = complete
        self.method = f"llm-grader:{model}"

    def grade(self, question: str, evidence: Sequence[Evidence]) -> GradeReport:
        if not evidence:
            return GradeReport(RetrievalGrade.INSUFFICIENT, None, self.method)
        response = self._complete(
            GenerationRequest(
                purpose=GenerationPurpose.GRADE,
                system=GRADE_SYSTEM,
                prompt=grade_prompt(question, evidence),
                question=question,
                evidence=tuple(evidence),
                max_output_tokens=8,
            )
        )
        match = _VERDICT.search(response.text)
        grade = RetrievalGrade(match.group(1).lower()) if match else RetrievalGrade.PARTIAL
        return GradeReport(grade, None, self.method)
