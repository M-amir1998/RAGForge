"""Evidence-support checks (faithfulness heuristics).

These estimate whether the answer's sentences are backed by the evidence.
They are heuristics and are reported with the name of the method that
produced them; they are not a correctness guarantee.

Known failure modes of the lexical check: it accepts a sentence that reuses
the evidence's words but reverses its meaning ("is enabled" vs "is not
enabled"), and it rejects a correct paraphrase that shares few words.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from ragforge.contracts.generation import GenerationPurpose, GenerationRequest, GenerationResponse
from ragforge.contracts.models import Evidence
from ragforge.generation.prompts import VERIFY_SYSTEM, verify_prompt
from ragforge.grounding.citations import LABEL_PATTERN, MARKER_PATTERN, strip_markers
from ragforge.text.normalize import split_sentences
from ragforge.text.tokenize import lexical_terms

_VERDICT = re.compile(r"^\s*(\d+)\s*[:.)-]\s*(SUPPORTED|UNSUPPORTED)\b", re.IGNORECASE)


@dataclass(frozen=True)
class SupportReport:
    score: float
    method: str
    unsupported: tuple[str, ...]
    sentences: int


class SupportChecker(Protocol):
    method: str
    uses_llm: bool

    def check(self, answer: str, evidence: Sequence[Evidence]) -> SupportReport: ...


def answer_sentences(answer: str) -> list[tuple[str, tuple[str, ...]]]:
    """Split an answer into ``(sentence without markers, cited labels)`` pairs.

    A citation marker directly after a sentence's final punctuation belongs to
    that sentence, so markers are attached before splitting.
    """
    attached = re.sub(r"([.!?])\s*((?:\[[^\]]*\]\s*)+)", r" \2\1 ", answer)
    result: list[tuple[str, tuple[str, ...]]] = []
    for sentence in split_sentences(attached):
        labels: dict[str, None] = {}
        for match in MARKER_PATTERN.finditer(sentence):
            for label in LABEL_PATTERN.findall(match.group(1)):
                labels.setdefault(label, None)
        plain = strip_markers(sentence)
        if lexical_terms(plain):
            result.append((plain, tuple(labels)))
    return result


class LexicalSupportChecker:
    """A sentence counts as supported when at least ``threshold`` of its content
    terms occur in the passages it cites (or in any passage, if it cites none).
    Score = supported sentences / sentences."""

    method = "lexical-overlap-v1"
    uses_llm = False

    def __init__(self, threshold: float = 0.6) -> None:
        self.threshold = threshold

    def check(self, answer: str, evidence: Sequence[Evidence]) -> SupportReport:
        by_label = {item.label: set(lexical_terms(item.text)) for item in evidence}
        everything: set[str] = set().union(*by_label.values()) if by_label else set()
        sentences = answer_sentences(answer)
        unsupported: list[str] = []
        for sentence, labels in sentences:
            terms = set(lexical_terms(sentence))
            cited = [by_label[label] for label in labels if label in by_label]
            pool: set[str] = set().union(*cited) if cited else everything
            if len(terms & pool) / len(terms) < self.threshold:
                unsupported.append(sentence)
        total = len(sentences)
        score = 1.0 if total == 0 else (total - len(unsupported)) / total
        return SupportReport(score, self.method, tuple(unsupported), total)


class LLMSupportChecker:
    """Asks a model to label each answer sentence as supported or not.

    Lines the model does not return a verdict for count as unsupported, so a
    malformed reply can only make the check stricter, never more lenient.
    """

    uses_llm = True

    def __init__(
        self, complete: Callable[[GenerationRequest], GenerationResponse], model: str
    ) -> None:
        self._complete = complete
        self.method = f"llm-judge:{model}"

    def check(self, answer: str, evidence: Sequence[Evidence]) -> SupportReport:
        sentences = [sentence for sentence, _ in answer_sentences(answer)]
        if not sentences:
            return SupportReport(1.0, self.method, (), 0)
        if not evidence:
            return SupportReport(0.0, self.method, tuple(sentences), len(sentences))
        response = self._complete(
            GenerationRequest(
                purpose=GenerationPurpose.VERIFY,
                system=VERIFY_SYSTEM,
                prompt=verify_prompt(sentences, evidence),
                max_output_tokens=16 * len(sentences) + 16,
            )
        )
        supported: set[int] = set()
        for line in response.text.splitlines():
            match = _VERDICT.match(line)
            if match and match.group(2).upper() == "SUPPORTED":
                supported.add(int(match.group(1)))
        unsupported = tuple(
            sentence for number, sentence in enumerate(sentences, 1) if number not in supported
        )
        score = (len(sentences) - len(unsupported)) / len(sentences)
        return SupportReport(score, self.method, unsupported, len(sentences))


__all__ = [
    "LLMSupportChecker",
    "LexicalSupportChecker",
    "SupportChecker",
    "SupportReport",
    "answer_sentences",
]
