"""Context assembly: turn ranked hits into a bounded, labelled evidence list."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from ragforge.contracts.models import Chunk, Evidence, RetrievedChunk, SourceSpan
from ragforge.contracts.protocols import Tokenizer
from ragforge.grounding.injection import scan_for_injection
from ragforge.retrieval.rerank import jaccard, unique_hits
from ragforge.text.normalize import sentence_spans
from ragforge.text.tokenize import lexical_terms


class SectionLookup(Protocol):
    def get_section_chunks(self, section_id: str) -> list[Chunk]: ...


@dataclass(frozen=True)
class AssembledContext:
    """Evidence chosen for generation plus what was left out and why."""

    evidence: tuple[Evidence, ...]
    token_count: int
    #: chunk id -> reason ("redundant", "budget", "max_items", "same_section",
    #: "suspected_injection")
    dropped: dict[str, str] = field(default_factory=dict)
    #: chunk id -> names of the injection rules it matched (kept or dropped).
    flagged: dict[str, tuple[str, ...]] = field(default_factory=dict)


class ContextAssembler:
    """Selects evidence in rank order under a token budget.

    Steps, in order:

    1. De-duplicate hits by chunk id, and scan each passage for instruction-like
       text (see :mod:`ragforge.grounding.injection`). Depending on
       ``injection_filter`` a flagged passage is dropped, kept but reported, or
       not scanned at all.
    2. Optionally expand a hit to its enclosing section (parent/child
       retrieval). Several hits from one section collapse into one item.
    3. Drop near-duplicates: a candidate whose term set has Jaccard similarity
       of at least ``redundancy_threshold`` with an already selected item.
    4. Optionally compress each item to the sentences most related to the
       question (kept verbatim and in document order).
    5. Add items while they fit in ``max_tokens``; the first item is truncated
       on a token boundary rather than dropped if it alone is too large.

    Every evidence item keeps the id and span of the chunk it came from, so a
    citation can always be traced back to the source, even after compression.
    Token counts use the configured tokenizer (an estimate unless it is the
    generator's own tokenizer).
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        *,
        max_tokens: int = 1_200,
        max_items: int = 6,
        redundancy_threshold: float = 0.9,
        compress: bool = False,
        parent_expansion: bool = False,
        sections: SectionLookup | None = None,
        compressed_sentences: int = 3,
        injection_filter: str = "drop",
    ) -> None:
        if injection_filter not in {"drop", "flag", "off"}:
            raise ValueError("injection_filter must be 'drop', 'flag' or 'off'")
        self.injection_filter = injection_filter
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.max_items = max_items
        self.redundancy_threshold = redundancy_threshold
        self.compress = compress
        self.parent_expansion = parent_expansion and sections is not None
        self.sections = sections
        self.compressed_sentences = compressed_sentences

    def assemble(self, question: str, hits: Sequence[RetrievedChunk]) -> AssembledContext:
        evidence: list[Evidence] = []
        term_sets: list[set[str]] = []
        dropped: dict[str, str] = {}
        flagged: dict[str, tuple[str, ...]] = {}
        sections_used: set[str] = set()
        used = 0
        item_budget = max(32, self.max_tokens // 2) if self.parent_expansion else self.max_tokens

        for hit in unique_hits(hits):
            chunk = hit.chunk
            if self.injection_filter != "off":
                rules = scan_for_injection(chunk.text)
                if rules:
                    flagged[chunk.chunk_id] = rules
                    if self.injection_filter == "drop":
                        dropped[chunk.chunk_id] = "suspected_injection"
                        continue
            if len(evidence) >= self.max_items:
                dropped[chunk.chunk_id] = "max_items"
                continue
            text, span = chunk.text, chunk.span
            if self.parent_expansion and chunk.section_id:
                if chunk.section_id in sections_used:
                    dropped[chunk.chunk_id] = "same_section"
                    continue
                expanded = self._expand(chunk, item_budget)
                if expanded is not None:
                    text, span = expanded
                    sections_used.add(chunk.section_id)
            terms = set(lexical_terms(text))
            if any(jaccard(terms, other) >= self.redundancy_threshold for other in term_sets):
                dropped[chunk.chunk_id] = "redundant"
                continue
            truncated = False
            if self.compress:
                compressed = self._compress(question, text)
                truncated = compressed != text
                text = compressed
            tokens = self.tokenizer.count(text)
            if used + tokens > self.max_tokens:
                if evidence:
                    dropped[chunk.chunk_id] = "budget"
                    continue
                text = self._truncate(text, self.max_tokens)
                tokens = self.tokenizer.count(text)
                truncated = True
            used += tokens
            term_sets.append(terms)
            evidence.append(
                Evidence(
                    label=f"E{len(evidence) + 1}",
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    source=chunk.source,
                    title=chunk.title,
                    text=text,
                    span=span,
                    score=hit.score,
                    truncated=truncated,
                )
            )
        return AssembledContext(
            evidence=tuple(evidence), token_count=used, dropped=dropped, flagged=flagged
        )

    # ------------------------------------------------------------------ steps

    def _expand(self, chunk: Chunk, budget: int) -> tuple[str, SourceSpan] | None:
        """Stitch the chunks of a section back together, if they fit the budget."""
        if self.sections is None or chunk.section_id is None:
            return None
        siblings = self.sections.get_section_chunks(chunk.section_id)
        if len(siblings) < 2:
            return None
        parts: list[str] = []
        cursor = siblings[0].span.start
        for sibling in siblings:
            if sibling.span.start > cursor and parts:
                parts.append("\n\n")  # units are separated by blank lines in the source
            overlap = max(0, cursor - sibling.span.start)
            parts.append(sibling.text[overlap:])
            cursor = max(cursor, sibling.span.end)
        text = "".join(parts)
        if self.tokenizer.count(text) > budget:
            return None
        span = SourceSpan(
            start=siblings[0].span.start,
            end=siblings[-1].span.end,
            page=siblings[0].span.page,
            heading_path=chunk.span.heading_path,
        )
        return text, span

    def _compress(self, question: str, text: str) -> str:
        """Keep the sentences sharing the most terms with the question."""
        spans = sentence_spans(text)
        if len(spans) <= self.compressed_sentences:
            return text
        query_terms = set(lexical_terms(question))
        scored = []
        for position, (start, end) in enumerate(spans):
            overlap = len(query_terms & set(lexical_terms(text[start:end])))
            scored.append((-overlap, position))
        keep = sorted(position for _, position in sorted(scored)[: self.compressed_sentences])
        return "\n".join(text[spans[position][0] : spans[position][1]] for position in keep)

    def _truncate(self, text: str, max_tokens: int) -> str:
        spans = self.tokenizer.spans(text)
        if len(spans) <= max_tokens:
            return text
        return text[: spans[max_tokens - 1][1]]
