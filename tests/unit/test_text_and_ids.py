from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from ragforge.contracts.ids import chunk_id_for, content_hash, document_id_for_source, stable_hash
from ragforge.text import (
    RegexTokenizer,
    fold,
    lexical_terms,
    normalize_text,
    sentence_spans,
    split_sentences,
)


def test_normalize_unifies_newlines_and_strips_control_characters() -> None:
    raw = "\ufeffLine one  \r\nLine two\r\r\n\n\n\nLine\x00 three\t \n"
    assert normalize_text(raw) == "Line one\nLine two\n\nLine three"


def test_normalize_composes_unicode_so_equal_text_hashes_equally() -> None:
    decomposed = "Cafe\u0301"  # "e" followed by a combining accent
    composed = "Caf\u00e9"
    assert normalize_text(decomposed) == composed
    assert content_hash(normalize_text(decomposed)) == content_hash(composed)


@given(st.text())
def test_normalize_is_idempotent(text: str) -> None:
    once = normalize_text(text)
    assert normalize_text(once) == once


def test_sentence_spans_point_at_the_sentences() -> None:
    text = "Retries stop after 3 attempts. Is that configurable? Yes!\n\nNew paragraph here"
    sentences = [text[start:end] for start, end in sentence_spans(text)]
    assert sentences == [
        "Retries stop after 3 attempts.",
        "Is that configurable?",
        "Yes!",
        "New paragraph here",
    ]
    assert split_sentences("") == []


def test_sentence_split_keeps_decimals_and_identifiers_together() -> None:
    assert split_sentences("Version 2.4 raised gateway.max_retries to 3. Done.") == [
        "Version 2.4 raised gateway.max_retries to 3.",
        "Done.",
    ]


def test_tokenizer_offsets_reproduce_tokens_for_multilingual_text() -> None:
    text = "Übergabe isn't over: 重试 retry-after=30s!"
    tokenizer = RegexTokenizer()
    tokens = [text[start:end] for start, end in tokenizer.spans(text)]
    assert tokens == ["Übergabe", "isn't", "over", ":", "重试", "retry-after", "=", "30s", "!"]
    assert tokenizer.count(text) == len(tokens)


@given(st.text(max_size=200))
def test_tokenizer_spans_are_ordered_and_non_overlapping(text: str) -> None:
    previous_end = 0
    for start, end in RegexTokenizer().spans(text):
        assert previous_end <= start < end <= len(text)
        assert not text[start:end].isspace()
        previous_end = end


def test_lexical_terms_fold_case_accents_plurals_and_split_identifiers() -> None:
    assert fold("Señal ÜBER") == "senal uber"
    assert lexical_terms("The Retries of max_retries and HTTP-429 policies") == [
        "retry",
        "max",
        "retry",
        "http",
        "429",
        "policy",
    ]
    assert lexical_terms("retried retrying scheduled schedules stopped running") == [
        "retry",
        "retry",
        "schedul",
        "schedul",
        "stop",
        "run",
    ]
    # Words that only look like they carry a suffix are left alone.
    assert lexical_terms("speed string status thing class") == [
        "speed",
        "string",
        "status",
        "thing",
        "class",
    ]
    assert lexical_terms("led leads written writes") == ["lead", "lead", "writ", "writ"]
    assert lexical_terms("the of and", remove_stopwords=True) == []
    assert lexical_terms("the status", remove_stopwords=False) == ["the", "status"]


def test_document_ids_are_stable_readable_and_separator_independent() -> None:
    posix = document_id_for_source("docs/guide/retry policy.md")
    windows = document_id_for_source("docs\\guide\\retry policy.md")
    assert posix == windows
    assert posix.startswith("docs-guide-retry-policy.md-")
    assert document_id_for_source("a/b.md") != document_id_for_source("a-b.md")


def test_chunk_ids_depend_on_document_version_and_span() -> None:
    base = chunk_id_for("doc", "hash1", 0, 10)
    assert base == chunk_id_for("doc", "hash1", 0, 10)
    assert base != chunk_id_for("doc", "hash2", 0, 10)
    assert base != chunk_id_for("doc", "hash1", 0, 11)
    assert base.startswith("doc:")


def test_stable_hash_is_order_sensitive_and_unambiguous() -> None:
    assert stable_hash("a", "b") != stable_hash("b", "a")
    assert stable_hash("ab", "c") != stable_hash("a", "bc")
