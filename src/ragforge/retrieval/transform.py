"""Query transformation: rewriting, multi-query expansion and decomposition.

Each transformer says whether it calls a model (``uses_llm``). The rule-based
ones are deterministic string manipulations and are named as such; they are
never presented as learned rewriting.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from ragforge.contracts.generation import GenerationPurpose, GenerationRequest, GenerationResponse
from ragforge.contracts.runtime import RunContext
from ragforge.generation.prompts import (
    DECOMPOSE_SYSTEM,
    REWRITE_SYSTEM,
    decompose_prompt,
    rewrite_prompt,
)
from ragforge.text.normalize import collapse_whitespace
from ragforge.text.tokenize import STOPWORDS, fold

Complete = Callable[[GenerationRequest, RunContext], GenerationResponse]

_LIST_PREFIX = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s*")
_WORDISH = re.compile(r"[^\W_]+(?:[-_.][^\W_]+)*", re.UNICODE)
_FILLER = frozenset(
    "please tell me explain describe show give find out about can could would should "
    "does do did is are was were what which who whom whose when where why how many much".split()
)
# "..., and ...?" / "X and what Y" style conjunctions that join two questions.
_CONJUNCTION = re.compile(
    r"\s*(?:,\s*and\s+|\s+and\s+(?=(?:what|which|who|when|where|why|how)\b)|;\s*)",
    re.IGNORECASE,
)
# "<head> the <noun phrase> that/which/who <clause>": the clause describes a
# bridge entity that has to be identified before the head can be answered.
_RELATIVE = re.compile(
    r"^(?P<head>.+?)\s+(?P<bridge>the\s+(?:[\w-]+\s+){1,4}?(?:that|which|who)\s+.+?)\??$",
    re.IGNORECASE,
)


def parse_lines(text: str, limit: int) -> list[str]:
    """Non-empty, de-duplicated lines of a model reply, list markers removed."""
    lines: dict[str, None] = {}
    for raw in text.splitlines():
        line = collapse_whitespace(_LIST_PREFIX.sub("", raw)).strip("\"'")
        if line:
            lines.setdefault(line, None)
    return list(lines)[:limit]


class IdentityTransformer:
    """Explicit no-op: the question is used as the search query."""

    name = "none"
    uses_llm = False

    def transform(self, query: str, ctx: RunContext) -> list[str]:
        return [query]


class KeywordRewriter:
    """Rule-based rewrite: adds a keyword-only form of the question.

    Question words, stopwords and filler are removed; identifiers such as
    ``max_retries`` or ``HTTP-429`` are kept intact. The original question
    stays first. This is string processing, not a learned rewriter.
    """

    name = "rule-keywords"
    uses_llm = False

    def transform(self, query: str, ctx: RunContext) -> list[str]:
        kept = [
            word
            for word in _WORDISH.findall(query)
            if fold(word) not in STOPWORDS and fold(word) not in _FILLER
        ]
        keywords = " ".join(kept)
        queries = [query]
        if keywords and fold(keywords) != fold(query.strip(" ?")):
            queries.append(keywords)
        ctx.event("transform", self.name, queries=len(queries))
        return queries


class LLMQueryExpander:
    """Model-written search queries (multi-query expansion).

    Returns the original question followed by up to ``variants`` rewrites. If
    the model returns nothing usable, only the original is returned and the
    fallback is recorded in the trace.
    """

    name = "llm-multi-query"
    uses_llm = True

    def __init__(self, complete: Complete, variants: int = 2) -> None:
        if variants < 1:
            raise ValueError("variants must be at least 1")
        self._complete = complete
        self.variants = variants

    def transform(self, query: str, ctx: RunContext) -> list[str]:
        response = self._complete(
            GenerationRequest(
                purpose=GenerationPurpose.REWRITE,
                system=REWRITE_SYSTEM,
                prompt=rewrite_prompt(query, self.variants),
                question=query,
                max_output_tokens=48 * self.variants,
            ),
            ctx,
        )
        rewrites = [line for line in parse_lines(response.text, self.variants) if line != query]
        ctx.event("transform", self.name, queries=1 + len(rewrites), fallback=not rewrites)
        return [query, *rewrites]


class RuleDecomposer:
    """Rule-based question decomposition for common multi-hop shapes.

    Handles two patterns and otherwise returns the question unchanged:

    * conjunctions: "When was X founded, and who leads it?" -> two questions;
    * a nested bridge clause: "Who leads the team that maintains the Ledger?"
      -> "Which team maintains the Ledger?" then "Who leads #1?".

    ``#1`` refers to the answer of the first sub-question; the multi-hop
    strategy substitutes it before searching. This is a deterministic
    heuristic for offline use and demos, and it misses any phrasing outside
    these two patterns.
    """

    name = "rule-decompose"
    uses_llm = False

    def __init__(self, max_parts: int = 3) -> None:
        self.max_parts = max_parts

    def transform(self, query: str, ctx: RunContext) -> list[str]:
        parts = self._split(query.strip())
        ctx.event("transform", self.name, parts=len(parts))
        return parts[: self.max_parts]

    def _split(self, query: str) -> list[str]:
        pieces = [piece.strip() for piece in _CONJUNCTION.split(query) if piece.strip()]
        if len(pieces) > 1:
            return [piece if piece.endswith("?") else piece + "?" for piece in pieces]
        match = _RELATIVE.match(query)
        if match:
            bridge = match.group("bridge")
            # "the team that maintains X" -> "Which team maintains X?"
            reworded = re.sub(r"^the\s+", "Which ", bridge, count=1, flags=re.IGNORECASE)
            reworded = re.sub(
                r"\s+(?:that|which|who)\s+", " ", reworded, count=1, flags=re.IGNORECASE
            )
            return [f"{reworded}?", f"{match.group('head')} #1?"]
        return [query]


class LLMDecomposer:
    """Model-written sub-questions, in answer order."""

    name = "llm-decompose"
    uses_llm = True

    def __init__(self, complete: Complete, max_parts: int = 3) -> None:
        self._complete = complete
        self.max_parts = max_parts

    def transform(self, query: str, ctx: RunContext) -> list[str]:
        response = self._complete(
            GenerationRequest(
                purpose=GenerationPurpose.DECOMPOSE,
                system=DECOMPOSE_SYSTEM.format(max_parts=self.max_parts),
                prompt=decompose_prompt(query),
                question=query,
                max_output_tokens=48 * self.max_parts,
            ),
            ctx,
        )
        parts = parse_lines(response.text, self.max_parts)
        ctx.event("transform", self.name, parts=len(parts) or 1, fallback=not parts)
        return parts or [query]
