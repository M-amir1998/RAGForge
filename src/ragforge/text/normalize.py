"""Deterministic text normalization and sentence splitting."""

from __future__ import annotations

import re
import unicodedata

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TRAILING_SPACE = re.compile(r"[ \t]+\n")
_MANY_BLANK_LINES = re.compile(r"\n{3,}")
# Sentence boundary: terminal punctuation followed by whitespace and something
# that looks like a sentence start. Deliberately simple and offset-preserving.
_SENTENCE_END = re.compile(
    r"(?<=[.!?\u3002\uff01\uff1f])[\"')\]]*\s+(?=[\"'(\[]*[^\W\d_a-z]|\d)|\n{2,}",
    re.UNICODE,
)


def normalize_text(text: str) -> str:
    """Canonical form stored in the index.

    Steps (order matters and is part of the document-hash contract):
    NFC Unicode normalization; CRLF/CR to LF; drop BOM and control characters;
    strip trailing spaces on each line; collapse 3+ newlines to 2; strip the
    ends. The result is what :class:`SourceSpan` offsets refer to.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = _TRAILING_SPACE.sub("\n", text)
    text = _MANY_BLANK_LINES.sub("\n\n", text)
    return text.strip()


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Half-open offsets of sentences; whitespace between sentences is excluded."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        _append_trimmed(text, start, match.start(), spans)
        start = match.end()
    _append_trimmed(text, start, len(text), spans)
    return spans


def split_sentences(text: str) -> list[str]:
    return [text[start:end] for start, end in sentence_spans(text)]


def collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def _append_trimmed(text: str, start: int, end: int, out: list[tuple[int, int]]) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if end > start:
        out.append((start, end))
