from __future__ import annotations

from collections.abc import Sequence

import pytest

from ragforge.contracts.errors import ProviderError
from ragforge.contracts.generation import GenerationRequest, GenerationResponse
from ragforge.contracts.models import Chunk, RetrievalScore, RetrievedChunk, ScoreKind
from ragforge.contracts.runtime import RunContext
from ragforge.retrieval.context import ContextAssembler
from ragforge.retrieval.rerank import (
    CrossEncoderReranker,
    LexicalReranker,
    MMRReranker,
    jaccard,
    unique_hits,
)
from ragforge.retrieval.transform import (
    IdentityTransformer,
    KeywordRewriter,
    LLMDecomposer,
    LLMQueryExpander,
    RuleDecomposer,
    parse_lines,
)
from ragforge.text import RegexTokenizer
from tests.helpers import make_chunk


def hit(chunk_id: str, text: str, rank: int, **kwargs: object) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=make_chunk(chunk_id, text, **kwargs),  # type: ignore[arg-type]
        score=RetrievalScore(value=1.0 / rank, kind=ScoreKind.RRF),
        rank=rank,
        retriever="hybrid",
    )


def ids(hits: Sequence[RetrievedChunk]) -> list[str]:
    return [item.chunk.chunk_id for item in hits]


# --------------------------------------------------------------------------- rerankers


def test_lexical_reranker_orders_by_query_term_coverage() -> None:
    candidates = [
        hit("a", "invoices are exported nightly", 1),
        hit("b", "the gateway retry policy uses backoff", 2),
        hit("c", "retry after the delay", 3),
    ]
    ranked = LexicalReranker().rerank("gateway retry policy", candidates, 3)
    assert ids(ranked) == ["b", "c", "a"]
    assert [item.rank for item in ranked] == [1, 2, 3]
    assert ranked[0].score.value == pytest.approx(1.0)
    assert ranked[1].score.value == pytest.approx(1 / 3)
    assert ranked[0].score.kind is ScoreKind.LEXICAL
    assert ranked[0].retriever == "hybrid+lexical"


def test_lexical_reranker_keeps_first_stage_order_on_ties_and_dedupes() -> None:
    candidates = [hit("a", "retry", 1), hit("b", "retry", 2), hit("a", "retry", 3)]
    assert ids(LexicalReranker().rerank("retry", candidates, 5)) == ["a", "b"]
    assert ids(LexicalReranker().rerank("retry", candidates, 1)) == ["a"]
    assert LexicalReranker().rerank("retry", [], 3) == []
    with pytest.raises(ValueError, match="top_n must be positive"):
        LexicalReranker().rerank("retry", candidates, 0)


def test_mmr_prefers_novel_passages_over_near_duplicates() -> None:
    candidates = [
        hit("a", "gateway retry policy backoff", 1),
        hit("a2", "gateway retry policy backoff jitter", 2),
        hit("b", "ledger backup retention", 3),
    ]
    assert ids(MMRReranker(1.0).rerank("q", candidates, 3)) == ["a", "a2", "b"]
    assert ids(MMRReranker(0.3).rerank("q", candidates, 3)) == ["a", "b", "a2"]
    assert ids(MMRReranker(0.3).rerank("q", candidates, 2)) == ["a", "b"]
    with pytest.raises(ValueError, match="between 0 and 1"):
        MMRReranker(1.5)


def test_jaccard_and_unique_hits() -> None:
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    assert jaccard(set(), {"a"}) == 0.0
    assert ids(unique_hits([hit("a", "x", 1), hit("b", "y", 2), hit("a", "x", 3)])) == ["a", "b"]


class _FakeCrossEncoder:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.pairs: list[tuple[str, str]] = []
        self.kwargs: dict[str, object] = {}

    def predict(self, pairs: list[tuple[str, str]], **kwargs: object) -> list[float]:
        self.pairs = pairs
        self.kwargs = kwargs
        return self.scores[: len(pairs)]


def test_cross_encoder_scores_only_the_candidate_limit() -> None:
    model = _FakeCrossEncoder([0.1, 0.9, 0.5])
    loads: list[str] = []

    def factory(name: str, revision: str | None, threads: int) -> _FakeCrossEncoder:
        loads.append(name)
        return model

    reranker = CrossEncoderReranker(
        "org/cross", max_candidates=3, batch_size=4, model_factory=factory
    )
    assert loads == []  # lazy
    candidates = [hit(c, f"text {c}", r) for r, c in enumerate("abcd", start=1)]
    ranked = reranker.rerank("question", candidates, 2)
    assert ids(ranked) == ["b", "c"]
    assert [item.score.value for item in ranked] == [0.9, 0.5]
    assert ranked[0].score.kind is ScoreKind.RERANK
    assert model.pairs == [("question", "text a"), ("question", "text b"), ("question", "text c")]
    assert model.kwargs["batch_size"] == 4
    reranker.rerank("again", candidates, 1)
    assert loads == ["org/cross"]  # loaded once
    assert reranker.rerank("q", [], 3) == []


def test_cross_encoder_rejects_unusable_scores() -> None:
    reranker = CrossEncoderReranker(
        "org/cross", model_factory=lambda *_: _FakeCrossEncoder([float("nan")])
    )
    with pytest.raises(ProviderError, match="unusable scores"):
        reranker.rerank("q", [hit("a", "text", 1)], 1)


# --------------------------------------------------------------------------- context assembly


def test_assembly_labels_evidence_in_rank_order_and_respects_budget() -> None:
    assembler = ContextAssembler(RegexTokenizer(), max_tokens=10, max_items=5)
    context = assembler.assemble(
        "q",
        [
            hit("a", "one two three four", 1),
            hit("b", "five six seven eight", 2),
            hit("c", "nine ten eleven twelve", 3),
            hit("d", "x y", 4),
        ],
    )
    assert [item.label for item in context.evidence] == ["E1", "E2", "E3"]
    assert [item.chunk_id for item in context.evidence] == ["a", "b", "d"]
    assert context.token_count == 10
    assert context.dropped == {"c": "budget"}


def test_first_item_is_truncated_on_a_token_boundary_instead_of_dropped() -> None:
    assembler = ContextAssembler(RegexTokenizer(), max_tokens=3)
    context = assembler.assemble("q", [hit("a", "alpha beta gamma delta epsilon", 1)])
    assert context.evidence[0].text == "alpha beta gamma"
    assert context.evidence[0].truncated is True
    assert context.evidence[0].chunk_id == "a"  # provenance survives truncation


def test_near_duplicates_and_item_limit_are_dropped_with_reasons() -> None:
    assembler = ContextAssembler(RegexTokenizer(), max_items=2, redundancy_threshold=0.8)
    context = assembler.assemble(
        "q",
        [
            hit("a", "gateway retry policy with backoff", 1),
            hit("dup", "Gateway retry policy with backoff.", 2),
            hit("b", "ledger backups", 3),
            hit("c", "scheduler leases", 4),
            hit("a", "gateway retry policy with backoff", 5),
        ],
    )
    assert [item.chunk_id for item in context.evidence] == ["a", "b"]
    assert context.dropped == {"dup": "redundant", "c": "max_items"}
    assert ContextAssembler(RegexTokenizer()).assemble("q", []).evidence == ()


def test_compression_keeps_the_most_relevant_sentences_verbatim() -> None:
    text = (
        "The service was introduced in 2019. The gateway retries three times. "
        "Lunch is at noon. Backoff starts at 200 ms for every retry. The office is green."
    )
    assembler = ContextAssembler(RegexTokenizer(), compress=True, compressed_sentences=2)
    item = assembler.assemble("gateway retry backoff", [hit("a", text, 1)]).evidence[0]
    assert item.text == (
        "The gateway retries three times.\nBackoff starts at 200 ms for every retry."
    )
    assert item.truncated is True
    for line in item.text.splitlines():
        assert line in text
    short = assembler.assemble("q", [hit("b", "Only one sentence.", 1)]).evidence[0]
    assert short.truncated is False


class _Sections:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks

    def get_section_chunks(self, section_id: str) -> list[Chunk]:
        return [chunk for chunk in self.chunks if chunk.section_id == section_id]


def test_parent_expansion_stitches_a_section_and_collapses_its_hits() -> None:
    source = "Alpha beta gamma.\n\nDelta epsilon zeta.\n\nEta theta iota."
    parts = ["Alpha beta gamma.", "Delta epsilon zeta.", "Eta theta iota."]
    chunks = [
        make_chunk(f"c{i}", part, ordinal=i, start=source.index(part), section_id="s1")
        for i, part in enumerate(parts)
    ]
    hits = [
        RetrievedChunk(
            chunk=chunks[1],
            score=RetrievalScore(value=1.0, kind=ScoreKind.RRF),
            rank=1,
            retriever="hybrid",
        ),
        RetrievedChunk(
            chunk=chunks[2],
            score=RetrievalScore(value=0.5, kind=ScoreKind.RRF),
            rank=2,
            retriever="hybrid",
        ),
    ]
    assembler = ContextAssembler(
        RegexTokenizer(), max_tokens=100, parent_expansion=True, sections=_Sections(chunks)
    )
    context = assembler.assemble("q", hits)
    assert len(context.evidence) == 1
    item = context.evidence[0]
    assert item.text == source
    assert (item.span.start, item.span.end) == (0, len(source))
    assert item.chunk_id == "c1"  # the matched child stays the citation target
    assert context.dropped == {"c2": "same_section"}


def test_parent_expansion_falls_back_to_the_chunk_when_the_section_is_too_big() -> None:
    chunks = [
        make_chunk("c0", "word " * 40, ordinal=0, start=0, section_id="s"),
        make_chunk("c1", "tiny hit", ordinal=1, start=300, section_id="s"),
    ]
    hits = [
        RetrievedChunk(
            chunk=chunks[1],
            score=RetrievalScore(value=1.0, kind=ScoreKind.RRF),
            rank=1,
            retriever="hybrid",
        )
    ]
    assembler = ContextAssembler(
        RegexTokenizer(), max_tokens=40, parent_expansion=True, sections=_Sections(chunks)
    )
    assert assembler.assemble("q", hits).evidence[0].text == "tiny hit"


# --------------------------------------------------------------------------- transforms


def scripted(text: str, seen: list[GenerationRequest] | None = None):  # type: ignore[no-untyped-def]
    def complete(request: GenerationRequest, ctx: RunContext) -> GenerationResponse:
        if seen is not None:
            seen.append(request)
        return GenerationResponse(text=text, model="scripted")

    return complete


def test_identity_and_keyword_rewriter_are_deterministic_rules() -> None:
    ctx = RunContext()
    assert IdentityTransformer().transform("What is X?", ctx) == ["What is X?"]
    rewriter = KeywordRewriter()
    assert rewriter.uses_llm is False
    assert rewriter.transform(
        "Can you please tell me what the default of max_retries is?", ctx
    ) == [
        "Can you please tell me what the default of max_retries is?",
        "default max_retries",
    ]
    assert rewriter.transform("gateway retries", ctx) == ["gateway retries"]
    assert rewriter.transform("What is HTTP-429?", ctx)[1] == "HTTP-429"


def test_parse_lines_strips_list_markers_and_duplicates() -> None:
    reply = '1. first query\n- second query\n\n* "third query"\n2) first query\n'
    assert parse_lines(reply, 5) == ["first query", "second query", "third query"]
    assert parse_lines(reply, 2) == ["first query", "second query"]


def test_llm_expander_returns_original_first_and_falls_back_when_empty() -> None:
    seen: list[GenerationRequest] = []
    ctx = RunContext()
    expander = LLMQueryExpander(scripted("gateway retry count\nWhat is X?\nretry limit", seen), 2)
    assert expander.transform("What is X?", ctx) == ["What is X?", "gateway retry count"]
    assert seen[0].purpose.value == "rewrite"
    assert expander.uses_llm is True
    assert LLMQueryExpander(scripted("   \n"), 2).transform("Q?", ctx) == ["Q?"]
    assert ctx.events[-1].data["fallback"] is True
    with pytest.raises(ValueError, match="at least 1"):
        LLMQueryExpander(scripted(""), 0)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (
            "Who leads the team that maintains the Ledger database?",
            ["Which team maintains the Ledger database?", "Who leads #1?"],
        ),
        (
            "When was the gateway released, and who maintains it?",
            ["When was the gateway released?", "who maintains it?"],
        ),
        ("What is the retry limit?", ["What is the retry limit?"]),
    ],
)
def test_rule_decomposer_patterns(question: str, expected: list[str]) -> None:
    assert RuleDecomposer().transform(question, RunContext()) == expected


def test_rule_decomposer_respects_max_parts_and_llm_decomposer_falls_back() -> None:
    ctx = RunContext()
    assert len(RuleDecomposer(max_parts=2).transform("A is what; B is what; C is what?", ctx)) == 2
    decomposer = LLMDecomposer(scripted("Which team maintains X?\nWho leads #1?\nextra"), 2)
    assert decomposer.transform("Q", ctx) == ["Which team maintains X?", "Who leads #1?"]
    assert LLMDecomposer(scripted(""), 3).transform("Q", ctx) == ["Q"]
