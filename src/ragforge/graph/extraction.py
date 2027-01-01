"""Rule-based entity and relation extraction for the evidence graph.

This is a deterministic, dependency-free extractor. It finds *surface*
entities: capitalized names ("Team Orion", "Mara Lindqvist"), acronyms and
codes ("HTTP", "LEDGER-409"), and identifiers in backticks or with a leading
``#``. It does not understand language: it cannot resolve pronouns, it treats
two different things with the same name as one entity, and it misses entities
written in lower case. Every mention keeps the chunk it came from, so anything
derived from the graph can be traced back to source text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import pairwise

from ragforge.text.normalize import collapse_whitespace, sentence_spans
from ragforge.text.tokenize import STOPWORDS, fold

_BACKTICK = re.compile(r"`([^`\n]{2,80})`")
_CODE = re.compile(r"(?<![\w-])(?:[A-Z][A-Z0-9]+-\d+|#[a-z][\w-]{2,})(?![\w-])")
# Runs of capitalized words on one line ("Team Orion", "University of Oxford").
_CAPITALIZED = re.compile(
    r"(?<![\w-])[A-Z][\w'\u2019-]*"
    r"(?:[ \t]+(?:of[ \t]+|de[ \t]+|van[ \t]+|von[ \t]+)?[A-Z0-9][\w'\u2019-]*)*"
)
# Markup that may precede the first word of a line: heading marks, list
# bullets, numbering, block quotes.
_LINE_PREFIX = re.compile(r"^[ \t]*(?:#{1,6}|[-*+>]|\d+[.)])[ \t]+", re.MULTILINE)
#: Capitalized function words that start sentences but name nothing.
_NOT_NAMES = frozenset(
    STOPWORDS
    | set(
        "all also although another any because before both but each either every few first "
        "however last many more most much neither new next no none not once one only other "
        "others our second several since so some such than though three two under until "
        "we while yes yet after again against between during here he she they them his her "
        "its above below over then thus therefore".split()
    )
)
_CONNECTOR_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


@dataclass(frozen=True)
class Entity:
    key: str
    name: str
    kind: str  # "name" or "identifier"


@dataclass(frozen=True)
class Relation:
    """``subject --predicate--> object`` as stated in one sentence of one chunk.

    ``predicate`` is the connecting text between the two mentions, not a
    normalized relation type. Relations are leads for retrieval, not facts.
    """

    subject: str
    predicate: str
    object: str


@dataclass(frozen=True)
class Extraction:
    entities: tuple[Entity, ...]
    relations: tuple[Relation, ...]


def entity_key(name: str, kind: str) -> str:
    """Normalization used for merging mentions: kind + case/accent-folded name.

    The kind is part of the key so that an identifier and a proper noun with
    the same spelling stay separate. Merging is still purely string based.
    """
    cleaned = collapse_whitespace(name).strip("'\u2019.,;:")
    cleaned = re.sub(r"['\u2019]s$", "", cleaned)
    return f"{kind}:{fold(cleaned)}"


def _opening_positions(text: str) -> set[int]:
    """Offsets where a sentence, heading or list item begins its first word."""
    positions = {start for start, _ in sentence_spans(text)}
    line_start = 0
    for line in text.splitlines(keepends=True):
        prefix = _LINE_PREFIX.match(line)
        positions.add(line_start + (prefix.end() if prefix else len(line) - len(line.lstrip())))
        line_start += len(line)
    return positions


class RuleEntityExtractor:
    name = "rule-v1"

    def __init__(self, max_entities: int = 24, max_connector_words: int = 8) -> None:
        self.max_entities = max_entities
        self.max_connector_words = max_connector_words

    def extract(self, text: str) -> Extraction:
        mentions = self._mentions(text)
        entities: dict[str, Entity] = {}
        for _, _, entity in mentions:
            if len(entities) >= self.max_entities and entity.key not in entities:
                continue
            entities.setdefault(entity.key, entity)
        kept = [mention for mention in mentions if mention[2].key in entities]
        return Extraction(tuple(entities.values()), tuple(self._relations(text, kept)))

    # ------------------------------------------------------------------ entities

    def _mentions(self, text: str) -> list[tuple[int, int, Entity]]:
        """Non-overlapping ``(start, end, entity)`` mentions in text order."""
        found: list[tuple[int, int, Entity]] = []
        taken: list[tuple[int, int]] = []

        def add(start: int, end: int, name: str, kind: str) -> None:
            if any(start < other_end and other_start < end for other_start, other_end in taken):
                return
            taken.append((start, end))
            found.append((start, end, Entity(entity_key(name, kind), name, kind)))

        for match in _BACKTICK.finditer(text):
            add(match.start(), match.end(), match.group(1).strip(), "identifier")
        for match in _CODE.finditer(text):
            add(match.start(), match.end(), match.group(), "identifier")

        sentence_starts = _opening_positions(text)
        candidates = [self._trim(text, match) for match in _CAPITALIZED.finditer(text)]
        candidates = [candidate for candidate in candidates if candidate[2]]
        mid_sentence = {fold(name) for start, _, name in candidates if start not in sentence_starts}
        for start, end, name in candidates:
            # A lone capitalized word that only ever starts a sentence is most
            # likely an ordinary word ("Requests are retried"), not a name.
            # Acronyms ("HTTP") are kept regardless of position.
            lone_opener = " " not in name and start in sentence_starts
            acronym = name.isupper() and len(name) > 1
            if lone_opener and not acronym and fold(name) not in mid_sentence:
                continue
            add(start, end, name, "name")
        return sorted(found, key=lambda item: item[0])

    @staticmethod
    def _trim(text: str, match: re.Match[str]) -> tuple[int, int, str]:
        """Drop leading function words ("The Gateway" -> "Gateway")."""
        start, end = match.span()
        words = match.group().split()
        while words and fold(words[0]) in _NOT_NAMES:
            start += len(words[0])
            while start < end and text[start].isspace():
                start += 1
            words.pop(0)
        while words and fold(words[-1]) in _NOT_NAMES:
            end -= len(words[-1])
            while end > start and text[end - 1].isspace():
                end -= 1
            words.pop()
        name = text[start:end].strip("'\u2019.,;:")
        if len(name) < 2 or name.isdigit():
            return start, end, ""
        return start, start + len(name), name

    # ------------------------------------------------------------------ relations

    def _relations(self, text: str, mentions: list[tuple[int, int, Entity]]) -> list[Relation]:
        """Link neighbouring mentions inside one sentence when a few words
        containing at least one content word connect them."""
        relations: dict[tuple[str, str, str], Relation] = {}
        for sentence_start, sentence_end in sentence_spans(text):
            inside = [m for m in mentions if sentence_start <= m[0] and m[1] <= sentence_end]
            for (_, left_end, left), (right_start, _, right) in pairwise(inside):
                if left.key == right.key:
                    continue
                connector = collapse_whitespace(text[left_end:right_start])
                words = _CONNECTOR_WORD.findall(connector)
                content = [word for word in words if fold(word) not in STOPWORDS]
                if not content or len(words) > self.max_connector_words:
                    continue
                predicate = " ".join(fold(word) for word in words)
                relations.setdefault(
                    (left.key, predicate, right.key), Relation(left.key, predicate, right.key)
                )
        return list(relations.values())
