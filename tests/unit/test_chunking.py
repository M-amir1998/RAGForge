from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ragforge.chunking import FixedChunker, MarkdownChunker, RecursiveChunker, SemanticChunker
from ragforge.contracts.models import Chunk, Document
from ragforge.contracts.protocols import Chunker
from ragforge.text import RegexTokenizer, normalize_text
from tests.helpers import AxisEmbedder

TOKENIZER = RegexTokenizer()


def doc(text: str, **kwargs: object) -> Document:
    return Document(document_id="doc", text=normalize_text(text), source="doc.md", **kwargs)  # type: ignore[arg-type]


def check_invariants(document: Document, chunks: list[Chunk], max_tokens: int) -> None:
    """The contract every chunker promises (see protocols.Chunker)."""
    for ordinal, chunk in enumerate(chunks):
        assert chunk.ordinal == ordinal
        assert document.text[chunk.span.start : chunk.span.end] == chunk.text
        assert chunk.text == chunk.text.strip()
        assert 0 < chunk.token_count <= max_tokens
        assert chunk.token_count == TOKENIZER.count(chunk.text)
        assert chunk.document_id == document.document_id
    starts = [chunk.span.start for chunk in chunks]
    assert starts == sorted(starts)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    # Every token of the document is inside at least one chunk.
    covered = [False] * len(document.text)
    for chunk in chunks:
        for position in range(chunk.span.start, chunk.span.end):
            covered[position] = True
    for start, end in TOKENIZER.spans(document.text):
        assert all(covered[start:end])


def chunkers(size: int, overlap: int) -> list[Chunker]:
    return [
        FixedChunker(TOKENIZER, size, overlap),
        RecursiveChunker(TOKENIZER, size, overlap),
        MarkdownChunker(TOKENIZER, size, overlap),
        SemanticChunker(TOKENIZER, size, overlap, AxisEmbedder(["retry", "backup"]), threshold=0.5),
    ]


@pytest.mark.parametrize("chunker", chunkers(12, 3), ids=lambda c: c.identity.name)
def test_empty_and_whitespace_documents_yield_no_chunks(chunker: Chunker) -> None:
    assert chunker.chunk(doc("")) == []
    assert chunker.chunk(doc(" \n\n\t ")) == []


@pytest.mark.parametrize("chunker", chunkers(12, 3), ids=lambda c: c.identity.name)
def test_chunkers_are_deterministic(chunker: Chunker) -> None:
    document = doc("Alpha beta gamma. " * 30)
    assert chunker.chunk(document) == chunker.chunk(document)


@settings(max_examples=60, deadline=None)
@given(
    text=st.text(alphabet=st.sampled_from(list("abcdé重 .!?\n#|-")), min_size=0, max_size=400),
    size=st.integers(min_value=8, max_value=40),
    overlap=st.integers(min_value=0, max_value=7),
)
def test_invariants_hold_for_arbitrary_text(text: str, size: int, overlap: int) -> None:
    document = doc(text)
    for chunker in chunkers(size, overlap):
        check_invariants(document, chunker.chunk(document), size)


def test_fixed_chunker_windows_and_overlap() -> None:
    document = doc(" ".join(f"w{i}" for i in range(25)))
    chunks = FixedChunker(TOKENIZER, 10, 4).chunk(document)
    assert [chunk.text.split()[0] for chunk in chunks] == ["w0", "w6", "w12", "w18"]
    assert [chunk.token_count for chunk in chunks] == [10, 10, 10, 7]
    assert chunks[0].text.split()[-4:] == chunks[1].text.split()[:4]


def test_fixed_chunker_single_short_document_is_one_chunk() -> None:
    chunks = FixedChunker(TOKENIZER, 50, 10).chunk(doc("just five small tokens here"))
    assert len(chunks) == 1
    assert chunks[0].span.start == 0


def test_recursive_chunker_keeps_paragraphs_whole_when_they_fit() -> None:
    first = "The gateway retries three times. Backoff starts at 200 ms."
    second = "Backups run every six hours. They are kept for 35 days."
    chunks = RecursiveChunker(TOKENIZER, 16, 0).chunk(doc(f"{first}\n\n{second}"))
    assert [chunk.text for chunk in chunks] == [first, second]


def test_recursive_chunker_splits_long_paragraph_on_sentences_with_overlap() -> None:
    sentences = [f"Sentence number {i} has exactly seven tokens." for i in range(6)]
    chunks = RecursiveChunker(TOKENIZER, 18, 8).chunk(doc(" ".join(sentences)))
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text.endswith(".")  # never cut inside a sentence
    assert chunks[1].text.startswith(sentences[1])  # one sentence carried over as overlap


def test_over_long_sentence_is_cut_on_token_boundaries() -> None:
    text = "word " * 100
    chunks = RecursiveChunker(TOKENIZER, 16, 0).chunk(doc(text))
    assert all(chunk.token_count <= 16 for chunk in chunks)
    assert sum(chunk.token_count for chunk in chunks) == 100


MARKDOWN = """# Guide

Intro paragraph.

## Retries

The gateway retries three times.

```bash
# this is a shell comment, not a heading
ragforge ask "question"
```

### Backoff

Backoff starts at 200 ms.

## Tables

| name | value |
|------|-------|
| max_retries | 3 |
"""


def test_markdown_chunker_tracks_heading_paths_and_sections() -> None:
    chunks = MarkdownChunker(TOKENIZER, 60, 0).chunk(doc(MARKDOWN))
    paths = [chunk.span.heading_path for chunk in chunks]
    assert paths == [
        ("Guide",),
        ("Guide", "Retries"),
        ("Guide", "Retries", "Backoff"),
        ("Guide", "Tables"),
    ]
    retries = chunks[1]
    assert "# this is a shell comment" in retries.text  # fenced code is not a heading
    assert retries.text.startswith("## Retries")
    table = chunks[3]
    assert "| max_retries | 3 |" in table.text
    assert len({chunk.section_id for chunk in chunks}) == 4
    assert all(chunk.section_id for chunk in chunks)


def test_markdown_chunks_of_one_section_share_a_section_id() -> None:
    body = " ".join(f"Sentence {i} talks about the retry policy in detail." for i in range(12))
    chunks = MarkdownChunker(TOKENIZER, 30, 0).chunk(doc(f"# Title\n\n## Long\n\n{body}"))
    long_section = [chunk for chunk in chunks if chunk.span.heading_path == ("Title", "Long")]
    assert len(long_section) > 1
    assert len({chunk.section_id for chunk in long_section}) == 1


def test_repeated_text_gets_distinct_chunk_ids() -> None:
    chunks = FixedChunker(TOKENIZER, 6, 0).chunk(doc("same words again " * 8))
    assert len(chunks) == 4
    assert chunks[0].text == chunks[1].text
    assert chunks[0].chunk_id != chunks[1].chunk_id


def test_page_numbers_follow_page_starts() -> None:
    text = "Page one text here.\n\nPage two text here."
    document = doc(text, page_starts=(0, text.index("Page two")))
    chunks = RecursiveChunker(TOKENIZER, 6, 0).chunk(document)
    assert [chunk.span.page for chunk in chunks] == [1, 2]


def test_semantic_chunker_breaks_where_topic_changes() -> None:
    text = (
        "Retry one more time. Retry with backoff. Retry after the delay. "
        "Backup runs nightly. Backup is kept long. Backup restores fast."
    )
    embedder = AxisEmbedder(["retry", "backup"])
    chunks = SemanticChunker(TOKENIZER, 200, 0, embedder, threshold=0.5).chunk(doc(text))
    assert len(chunks) == 2
    assert chunks[0].text.endswith("Retry after the delay.")
    assert chunks[1].text.startswith("Backup runs nightly.")
    assert embedder.calls == 1  # one bounded batch per document


def test_semantic_chunker_bounds_embedding_work() -> None:
    text = " ".join(f"Retry sentence {i}." for i in range(40))
    embedder = AxisEmbedder(["retry", "backup"])
    chunker = SemanticChunker(TOKENIZER, 20, 0, embedder, max_sentences=5)
    document = doc(text)
    check_invariants(document, chunker.chunk(document), 20)


def test_identity_records_parameters_and_tokenizer() -> None:
    identity = RecursiveChunker(TOKENIZER, 64, 8).identity
    assert identity.name == "recursive"
    assert identity.tokenizer == "regex-v1"
    assert identity.params == {"chunk_tokens": 64, "overlap_tokens": 8}
    with pytest.raises(ValueError, match="smaller than chunk_tokens"):
        FixedChunker(TOKENIZER, 10, 10)
