"""Shared machinery for all chunkers.

Every chunker reduces a document to *units* (character ranges that should stay
together: a paragraph, a sentence, a table) and then packs units greedily into
chunks of at most ``chunk_tokens`` tokens. Working on offsets into the
normalized document text, and never on copies, is what guarantees the
span invariant ``document.text[span.start:span.end] == chunk.text``.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from ragforge.contracts.ids import chunk_id_for, content_hash, stable_hash
from ragforge.contracts.models import Chunk, Document, SourceSpan
from ragforge.contracts.protocols import Tokenizer
from ragforge.text.normalize import sentence_spans


@dataclass(frozen=True)
class Unit:
    """A range of document text that is kept whole when it fits in a chunk."""

    start: int
    end: int
    #: A chunk boundary is forced before this unit (new section / topic shift).
    hard_break: bool = False
    heading_path: tuple[str, ...] = ()
    section_start: int | None = None


class TokenIndex:
    """Token offsets of a document, for O(log n) token counts of any range."""

    def __init__(self, text: str, tokenizer: Tokenizer) -> None:
        spans = tokenizer.spans(text)
        self.starts = [start for start, _ in spans]
        self.ends = [end for _, end in spans]

    def count(self, start: int, end: int) -> int:
        """Number of tokens that begin inside ``[start, end)``."""
        return bisect_left(self.starts, end) - bisect_left(self.starts, start)

    def split(self, start: int, end: int, max_tokens: int) -> list[tuple[int, int]]:
        """Cut a range into consecutive pieces of at most ``max_tokens`` tokens.

        Pieces start and end on token boundaries, so a multi-byte character or
        a word is never cut in half.
        """
        first = bisect_left(self.starts, start)
        last = bisect_left(self.starts, end)
        pieces: list[tuple[int, int]] = []
        for index in range(first, last, max_tokens):
            stop = min(index + max_tokens, last)
            pieces.append((self.starts[index], min(self.ends[stop - 1], end)))
        return pieces


def sentence_units(
    text: str, start: int, end: int, tokens: TokenIndex, max_tokens: int, template: Unit
) -> list[Unit]:
    """Split ``text[start:end]`` into sentence units; over-long sentences are cut
    on token boundaries. The first unit inherits ``template.hard_break``."""
    units: list[Unit] = []
    for rel_start, rel_end in sentence_spans(text[start:end]):
        s, e = start + rel_start, start + rel_end
        ranges = [(s, e)] if tokens.count(s, e) <= max_tokens else tokens.split(s, e, max_tokens)
        for piece_start, piece_end in ranges:
            units.append(
                Unit(
                    start=piece_start,
                    end=piece_end,
                    hard_break=template.hard_break and not units,
                    heading_path=template.heading_path,
                    section_start=template.section_start,
                )
            )
    return units


def pack_units(
    document: Document,
    units: list[Unit],
    tokens: TokenIndex,
    *,
    chunk_tokens: int,
    overlap_tokens: int,
) -> list[Chunk]:
    """Greedily pack units into chunks.

    A chunk is closed when the next unit would exceed ``chunk_tokens`` or has a
    hard break. The next chunk then starts with the trailing units of the
    previous one whose combined size is at most ``overlap_tokens`` (never across
    a hard break), and always contains at least one new unit, so the loop makes
    progress on every iteration.
    """
    document_hash = content_hash(document.text)
    chunks: list[Chunk] = []
    current: list[Unit] = []
    fresh = 0  # units in ``current`` that are not overlap from the previous chunk

    def flush() -> None:
        nonlocal current, fresh
        if fresh:
            chunks.append(_make_chunk(document, document_hash, current, len(chunks), tokens))
        current, fresh = [], 0

    for unit in units:
        if current and unit.hard_break:
            flush()
        elif current and tokens.count(current[0].start, unit.end) > chunk_tokens:
            previous = current
            flush()
            current = _overlap_tail(previous, tokens, overlap_tokens, unit, chunk_tokens)
        current.append(unit)
        fresh += 1
    flush()
    return chunks


def _overlap_tail(
    previous: list[Unit], tokens: TokenIndex, overlap_tokens: int, nxt: Unit, chunk_tokens: int
) -> list[Unit]:
    tail: list[Unit] = []
    for unit in reversed(previous):
        start = unit.start
        if tokens.count(start, previous[-1].end) > overlap_tokens:
            break
        if tokens.count(start, nxt.end) > chunk_tokens:
            break
        tail.insert(0, unit)
    return tail


def _make_chunk(
    document: Document, document_hash: str, units: list[Unit], ordinal: int, tokens: TokenIndex
) -> Chunk:
    start, end = units[0].start, units[-1].end
    first = units[0]
    section_id = None
    if first.section_start is not None:
        section_id = stable_hash(document.document_id, document_hash, str(first.section_start))[:16]
    return Chunk(
        chunk_id=chunk_id_for(document.document_id, document_hash, start, end),
        document_id=document.document_id,
        document_hash=document_hash,
        ordinal=ordinal,
        text=document.text[start:end],
        span=SourceSpan(
            start=start,
            end=end,
            page=_page_of(document, start),
            heading_path=first.heading_path,
        ),
        token_count=tokens.count(start, end),
        source=document.source,
        title=document.title,
        section_id=section_id,
        metadata=dict(document.metadata),
    )


def _page_of(document: Document, offset: int) -> int | None:
    if not document.page_starts:
        return None
    return max(1, bisect_right(document.page_starts, offset))
