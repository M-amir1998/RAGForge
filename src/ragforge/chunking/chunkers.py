"""The four bundled chunking strategies."""

from __future__ import annotations

import re

import numpy as np

from ragforge.chunking.core import TokenIndex, Unit, pack_units, sentence_units
from ragforge.contracts.models import Chunk, ChunkingIdentity, Document
from ragforge.contracts.protocols import Embedder, Tokenizer
from ragforge.text.normalize import sentence_spans

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE = re.compile(r"^(```|~~~)")


class _BaseChunker:
    name = "base"
    version = 1

    def __init__(self, tokenizer: Tokenizer, chunk_tokens: int, overlap_tokens: int) -> None:
        if overlap_tokens >= chunk_tokens:
            raise ValueError("overlap_tokens must be smaller than chunk_tokens")
        self.tokenizer = tokenizer
        self.chunk_tokens = chunk_tokens
        self.overlap_tokens = overlap_tokens
        self.identity = ChunkingIdentity(
            name=self.name,
            version=self.version,
            tokenizer=tokenizer.name,
            params={"chunk_tokens": chunk_tokens, "overlap_tokens": overlap_tokens},
        )

    def _pack(self, document: Document, units: list[Unit], tokens: TokenIndex) -> list[Chunk]:
        return pack_units(
            document,
            units,
            tokens,
            chunk_tokens=self.chunk_tokens,
            overlap_tokens=self.overlap_tokens,
        )


class FixedChunker(_BaseChunker):
    """Sliding window of ``chunk_tokens`` tokens advancing by
    ``chunk_tokens - overlap_tokens``. Ignores sentence and paragraph structure."""

    name = "fixed"

    def chunk(self, document: Document) -> list[Chunk]:
        tokens = TokenIndex(document.text, self.tokenizer)
        total = len(tokens.starts)
        stride = self.chunk_tokens - self.overlap_tokens
        units: list[Unit] = []
        for first in range(0, total, stride):
            last = min(first + self.chunk_tokens, total)
            # Each window is its own chunk: a hard break stops the packer from
            # merging or re-overlapping windows.
            units.append(Unit(tokens.starts[first], tokens.ends[last - 1], hard_break=True))
            if last == total:
                break
        return self._pack(document, units, tokens)


class RecursiveChunker(_BaseChunker):
    """Paragraph-aware splitting: whole paragraphs are kept together when they
    fit, otherwise they are split into sentences, and over-long sentences into
    token windows. Overlap consists of whole trailing units."""

    name = "recursive"

    def chunk(self, document: Document) -> list[Chunk]:
        tokens = TokenIndex(document.text, self.tokenizer)
        units = _paragraph_units(document.text, 0, len(document.text), tokens, self.chunk_tokens)
        return self._pack(document, units, tokens)


class MarkdownChunker(_BaseChunker):
    """Structure-aware Markdown splitting.

    A heading starts a new section and forces a chunk boundary. Each chunk
    records the heading path (``("Guide", "Retries")``) and a ``section_id``
    shared by all chunks of that section, which parent/child retrieval uses to
    expand a hit to its whole section. Fenced code blocks are never mistaken
    for headings, and a table is kept in one unit when it fits.
    """

    name = "markdown"

    def chunk(self, document: Document) -> list[Chunk]:
        text = document.text
        tokens = TokenIndex(text, self.tokenizer)
        units: list[Unit] = []
        for start, end, path in _markdown_sections(text):
            section_units = _paragraph_units(text, start, end, tokens, self.chunk_tokens)
            for position, unit in enumerate(section_units):
                units.append(
                    Unit(
                        unit.start,
                        unit.end,
                        hard_break=position == 0,
                        heading_path=path,
                        section_start=start,
                    )
                )
        return self._pack(document, units, tokens)


class SemanticChunker(_BaseChunker):
    """Embedding-based boundary detection.

    Sentences are embedded and a boundary is placed wherever the cosine
    similarity of two neighbouring sentences drops below ``threshold``. Size
    limits still apply, so a long coherent passage is split by the packer.
    The work is bounded by ``max_sentences``; longer documents fall back to
    paragraph-aware splitting for the remainder.
    """

    name = "semantic"

    def __init__(
        self,
        tokenizer: Tokenizer,
        chunk_tokens: int,
        overlap_tokens: int,
        embedder: Embedder,
        threshold: float = 0.35,
        max_sentences: int = 2_000,
    ) -> None:
        super().__init__(tokenizer, chunk_tokens, overlap_tokens)
        self.embedder = embedder
        self.threshold = threshold
        self.max_sentences = max_sentences
        self.identity = self.identity.model_copy(
            update={
                "params": {
                    **self.identity.params,
                    "threshold": threshold,
                    "embedding": embedder.identity.key,
                }
            }
        )

    def chunk(self, document: Document) -> list[Chunk]:
        text = document.text
        tokens = TokenIndex(text, self.tokenizer)
        sentences = sentence_spans(text)
        head = sentences[: self.max_sentences]
        units: list[Unit] = []
        if head:
            vectors = self.embedder.embed_documents([text[s:e] for s, e in head])
            similarity = np.einsum("ij,ij->i", vectors[:-1], vectors[1:])
            for position, (start, end) in enumerate(head):
                shift = position > 0 and float(similarity[position - 1]) < self.threshold
                units.extend(
                    sentence_units(
                        text, start, end, tokens, self.chunk_tokens, Unit(0, 0, hard_break=shift)
                    )
                )
        if len(sentences) > self.max_sentences:
            rest_start = sentences[self.max_sentences][0]
            rest = _paragraph_units(text, rest_start, len(text), tokens, self.chunk_tokens)
            units.extend(rest)
        return self._pack(document, units, tokens)


# --------------------------------------------------------------------------- helpers


def _paragraph_units(
    text: str, start: int, end: int, tokens: TokenIndex, max_tokens: int
) -> list[Unit]:
    units: list[Unit] = []
    for para_start, para_end in _paragraph_spans(text, start, end):
        if tokens.count(para_start, para_end) <= max_tokens:
            units.append(Unit(para_start, para_end))
        else:
            units.extend(sentence_units(text, para_start, para_end, tokens, max_tokens, Unit(0, 0)))
    return units


def _paragraph_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = start
    for match in _PARAGRAPH_BREAK.finditer(text, start, end):
        _append_stripped(text, cursor, match.start(), spans)
        cursor = match.end()
    _append_stripped(text, cursor, end, spans)
    return spans


def _append_stripped(text: str, start: int, end: int, out: list[tuple[int, int]]) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if end > start:
        out.append((start, end))


def _markdown_sections(text: str) -> list[tuple[int, int, tuple[str, ...]]]:
    """``(start, end, heading_path)`` for each section, heading line included."""
    sections: list[tuple[int, int, tuple[str, ...]]] = []
    stack: list[tuple[int, str]] = []
    section_start = 0
    section_path: tuple[str, ...] = ()
    in_fence = False
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if _FENCE.match(stripped):
            in_fence = not in_fence
        heading = None if in_fence else _HEADING.match(stripped)
        if heading:
            if text[section_start:offset].strip():
                sections.append((section_start, offset, section_path))
            level = len(heading.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading.group(2).strip()))
            section_start = offset
            section_path = tuple(title for _, title in stack)
        offset += len(line)
    if text[section_start:].strip():
        sections.append((section_start, len(text), section_path))
    return sections
