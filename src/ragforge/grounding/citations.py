"""Parsing citations out of model output and checking their integrity.

Integrity is a *mechanical* property: every citation points at a passage that
was really shown to the model, with the right ids, and any quote is verbatim.
It does not say the passage supports the claim; that is the separate,
heuristic job of :mod:`ragforge.grounding.support`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ragforge.contracts.models import Citation, Evidence
from ragforge.generation.prompts import ABSTAIN_TOKEN
from ragforge.text.normalize import collapse_whitespace, split_sentences
from ragforge.text.tokenize import lexical_terms

# [E1], [E1, E2], [E1 "verbatim quote"]
MARKER_PATTERN = re.compile(r"\[\s*(E\d+(?:\s*,\s*E\d+)*)\s*(?:\"([^\"\]]{1,600})\")?\s*\]")
LABEL_PATTERN = re.compile(r"E\d+")


@dataclass(frozen=True)
class ParsedAnswer:
    """Model output split into text and citation references."""

    text: str
    abstained: bool
    #: ``(label, quote or None)`` in order of first appearance, de-duplicated.
    references: tuple[tuple[str, str | None], ...]
    #: Labels the model used that do not exist in the evidence.
    unknown_labels: tuple[str, ...]


@dataclass(frozen=True)
class CitationReport:
    ok: bool
    issues: tuple[str, ...]


_SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([.,;:!?])")


def strip_markers(text: str) -> str:
    """Answer text without citation markers (and without the gaps they leave)."""
    plain = collapse_whitespace(MARKER_PATTERN.sub(" ", text))
    return _SPACE_BEFORE_PUNCTUATION.sub(r"\1", plain)


def parse_answer(raw: str, evidence: Sequence[Evidence]) -> ParsedAnswer:
    text = raw.strip()
    # The abstention token counts only as the whole answer (optionally with
    # trailing punctuation): a model that answers *and* mentions the token has
    # not abstained.
    if strip_markers(text).strip(" .") == ABSTAIN_TOKEN or not text:
        return ParsedAnswer(text="", abstained=True, references=(), unknown_labels=())
    known = {item.label for item in evidence}
    references: dict[str, str | None] = {}
    unknown: dict[str, None] = {}
    for match in MARKER_PATTERN.finditer(text):
        quote = match.group(2)
        for label in LABEL_PATTERN.findall(match.group(1)):
            if label not in known:
                unknown.setdefault(label, None)
            elif references.get(label) is None:
                references[label] = quote
    return ParsedAnswer(
        text=text,
        abstained=False,
        references=tuple(references.items()),
        unknown_labels=tuple(unknown),
    )


def build_citations(
    parsed: ParsedAnswer, evidence: Sequence[Evidence], index_version: str
) -> tuple[Citation, ...]:
    """Create citations for the labels the model used.

    When the model gave no quote, the evidence sentence sharing the most terms
    with the answer is attached as a *located* quote. It is verbatim source
    text chosen by lexical match, a reading aid rather than proof of support.
    """
    by_label = {item.label: item for item in evidence}
    answer_terms = set(lexical_terms(strip_markers(parsed.text)))
    citations: list[Citation] = []
    for label, quote in parsed.references:
        item = by_label[label]
        citations.append(
            Citation(
                label=label,
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                source=item.source,
                span=item.span,
                quote=quote if quote is not None else _best_sentence(item.text, answer_terms),
                quote_origin="model" if quote is not None else "located",
                index_version=index_version,
            )
        )
    return tuple(citations)


def _best_sentence(text: str, answer_terms: set[str]) -> str | None:
    best, best_overlap = None, 0
    for sentence in split_sentences(text):
        overlap = len(answer_terms & set(lexical_terms(sentence)))
        if overlap > best_overlap:
            best, best_overlap = sentence, overlap
    return best


class CitationIntegrityValidator:
    """Deterministic checks of citations against the evidence shown to the model.

    For each citation: the label exists in the evidence; chunk id, document id,
    source and span equal those of that evidence item; the index version is
    the expected one; a quote, if present, occurs verbatim in the evidence text
    (whitespace-insensitive).
    """

    def __init__(self, index_version: str | None = None) -> None:
        self.index_version = index_version

    def validate(
        self, citations: Sequence[Citation], evidence: Sequence[Evidence]
    ) -> CitationReport:
        by_label = {item.label: item for item in evidence}
        issues: list[str] = []
        for citation in citations:
            item = by_label.get(citation.label)
            if item is None:
                issues.append(f"{citation.label}: not part of the evidence shown to the model")
                continue
            if citation.chunk_id != item.chunk_id:
                issues.append(f"{citation.label}: chunk id does not match the evidence")
            if citation.document_id != item.document_id or citation.source != item.source:
                issues.append(f"{citation.label}: document or source does not match the evidence")
            if citation.span != item.span:
                issues.append(f"{citation.label}: span does not match the evidence")
            if self.index_version is not None and citation.index_version != self.index_version:
                issues.append(f"{citation.label}: cites index version {citation.index_version}")
            if citation.quote is not None and collapse_whitespace(
                citation.quote
            ) not in collapse_whitespace(item.text):
                issues.append(f"{citation.label}: quote is not verbatim text of the passage")
        return CitationReport(ok=not issues, issues=tuple(issues))
