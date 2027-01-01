"""Tokenizers with exact character offsets.

The default :class:`RegexTokenizer` needs no dependencies and is what chunk
sizes and token budgets are measured in unless a model tokenizer is configured.
It is an *estimate* of model tokens: subword tokenizers usually produce more
tokens than it does for the same text (roughly 1.2-1.4x for English prose), so
budgets based on it should leave headroom. :class:`HFTokenizer` gives exact
counts for a specific model.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Any

from ragforge.contracts.errors import MissingExtraError

# A token is a run of letters/digits/marks (any script, with inner apostrophes
# or hyphens kept together), or a single non-space symbol. CJK and other
# scripts without spaces fall back to one token per character run, which only
# affects size estimates, never correctness of offsets.
_TOKEN = re.compile(r"[^\W_]+(?:['\u2019\-][^\W_]+)*|[^\s]", re.UNICODE)
_WORD = re.compile(r"[^\W_]+", re.UNICODE)

# Small, explicit English stopword list used for lexical scoring only.
STOPWORDS: frozenset[str] = frozenset(
    """a an and are as at be been but by can did do does for from had has have how i if in
    into is it its of on or that the their then there these this to was were what when where
    which who whom whose why will with would you your""".split()
)


class RegexTokenizer:
    """Unicode-aware word/punctuation tokenizer ("regex-v1")."""

    name = "regex-v1"

    def spans(self, text: str) -> list[tuple[int, int]]:
        return [match.span() for match in _TOKEN.finditer(text)]

    def count(self, text: str) -> int:
        return sum(1 for _ in _TOKEN.finditer(text))


class HFTokenizer:
    """Adapter for a Hugging Face ``tokenizers`` tokenizer (exact model tokens).

    Loaded lazily; requires the ``embeddings`` extra. Loading a tokenizer by
    name may download its small vocabulary file on first use.
    """

    def __init__(self, model_name: str, revision: str | None = None) -> None:
        try:
            from tokenizers import Tokenizer as _Tokenizer  # type: ignore[import-not-found,unused-ignore]
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise MissingExtraError(f"tokenizer 'hf:{model_name}'", "embeddings") from exc
        self._tokenizer: Any = _Tokenizer.from_pretrained(model_name, revision=revision or "main")
        self.name = f"hf:{model_name}"

    def spans(self, text: str) -> list[tuple[int, int]]:
        encoding = self._tokenizer.encode(text, add_special_tokens=False)
        return [(int(start), int(end)) for start, end in encoding.offsets if end > start]

    def count(self, text: str) -> int:
        return len(self.spans(text))


def fold(text: str) -> str:
    """Case-fold and strip diacritics for lexical matching ("Café" -> "cafe")."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


_VOWELS = frozenset("aeiouy")
# A few frequent irregular verb forms that suffix stripping cannot relate.
# Only forms with one obvious base are listed ("left" and "found" are not).
_IRREGULAR = {
    "led": "lead", "ran": "run", "wrote": "write", "written": "write", "held": "hold",
    "built": "build", "made": "make", "took": "take", "taken": "take", "gave": "give",
    "given": "give", "kept": "keep", "sent": "send", "began": "begin", "begun": "begin",
    "won": "win", "paid": "pay", "sold": "sell", "bought": "buy", "met": "meet",
    "knew": "know", "known": "know", "grew": "grow", "grown": "grow", "became": "become",
}  # fmt: skip


@lru_cache(maxsize=50_000)
def _stem(term: str) -> str:
    """Light suffix stripping shared by indexing and querying.

    Removes plural and simple verb endings (``-s``, ``-es``, ``-ies``, ``-ed``,
    ``-ied``, ``-ing``) and a final ``-e``, so that "retries", "retried",
    "retrying" and "retry" meet, as do "schedule" and "scheduled". It is much
    more conservative than a Porter stemmer. A short table maps the most
    common irregular verb forms ("led" -> "lead"). Stems are matching keys,
    not words.
    """
    term = _IRREGULAR.get(term, term)
    if not term.isascii() or not term.isalpha() or len(term) < 4:
        return term
    if term.endswith(("ies", "ied")) and len(term) > 4:
        term = term[:-3] + "y"
    elif term.endswith(("sses", "shes", "ches", "xes")):
        term = term[:-2]
    elif term.endswith("s") and not term.endswith(("ss", "us", "is")):
        term = term[:-1]
    for suffix in ("ing", "ed"):
        stem = term[: -len(suffix)]
        if (
            term.endswith(suffix)
            and len(stem) >= 3
            and not stem.endswith("e")
            and any(char in _VOWELS for char in stem)
        ):
            # "stopped" -> "stop", "running" -> "run"
            if len(stem) > 3 and stem[-1] == stem[-2] and stem[-1] not in "ls":
                stem = stem[:-1]
            term = stem
            break
    if len(term) > 4 and term.endswith("e"):
        term = term[:-1]
    return term


def lexical_terms(text: str, *, remove_stopwords: bool = True, stem: bool = True) -> list[str]:
    """Terms used for BM25 and lexical overlap: folded words, optional stopword
    removal and light stemming. Identifier-like tokens such as ``HTTP-429`` or
    ``max_retries`` contribute their parts (``http``, ``429``, ``max``,
    ``retry``) because ``_`` and ``-`` are treated as separators."""
    terms: list[str] = []
    for match in _WORD.finditer(fold(text)):
        term = match.group()
        if remove_stopwords and term in STOPWORDS:
            continue
        terms.append(_stem(term) if stem else term)
    return terms


def make_tokenizer(spec: str) -> RegexTokenizer | HFTokenizer:
    """Build a tokenizer from a config string: ``regex`` or ``hf:<name>``."""
    if spec in {"regex", "regex-v1"}:
        return RegexTokenizer()
    if spec.startswith("hf:"):
        return HFTokenizer(spec[3:])
    raise ValueError(f"unknown tokenizer {spec!r}; expected 'regex' or 'hf:<name>'")
