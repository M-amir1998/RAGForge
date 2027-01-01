"""Control flow of the single-shot and advanced strategies."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from ragforge import AnswerStatus, PipelineConfig, RAGPipeline
from ragforge.contracts.errors import StrategyError
from ragforge.contracts.generation import GenerationRequest
from ragforge.generation.prompts import ABSTAIN_TOKEN
from ragforge.strategies import create_strategy, list_strategies
from tests.helpers import ScriptedGenerator

QUESTION = "How many times does the Gateway retry a failed upstream request?"


def kinds(result: object) -> list[str]:
    return [f"{event.kind}:{event.name}" for event in result.trace]  # type: ignore[attr-defined]


def use_generator(pipeline: RAGPipeline, generator: ScriptedGenerator) -> ScriptedGenerator:
    pipeline.toolbox.generator = generator
    return generator


@pytest.mark.parametrize(
    ("strategy", "retriever"), [("naive", "dense"), ("bm25", "bm25"), ("hybrid", "hybrid")]
)
def test_single_shot_strategies_retrieve_once_with_their_own_retriever(
    pipeline: RAGPipeline, strategy: str, retriever: str
) -> None:
    result = pipeline.ask(QUESTION, strategy=strategy)
    assert kinds(result) == [
        f"retrieve:{retriever}",
        "assemble:context",
        "generate:answer",
        "validate:citations",
        "terminate:completed",
    ]
    assert result.strategy == strategy
    assert (result.usage.retrieval_calls, result.usage.llm_calls) == (1, 1)
    assert result.status is AnswerStatus.ANSWERED
    assert result.citations[0].source == "documents/gateway.md"
    assert result.quality.citation_integrity is True
    assert result.run_id
    assert set(result.timings_ms) >= {"retrieval", "generation", "context"}


def test_hybrid_hits_record_ranks_from_both_retrievers(pipeline: RAGPipeline) -> None:
    result = pipeline.retrieve(QUESTION, retriever="hybrid", k=5)
    assert len(result.hits) == 5
    assert [hit.rank for hit in result.hits] == [1, 2, 3, 4, 5]
    assert {name for hit in result.hits for name in hit.component_ranks} == {"bm25", "dense"}
    top = result.hits[0]
    assert top.score.kind.value == "rrf"
    assert top.score.value == pytest.approx(
        sum(1 / (60 + rank) for rank in top.component_ranks.values())
    )


def test_no_evidence_abstains_without_calling_the_model(
    make_config: Callable[..., PipelineConfig],
) -> None:
    with RAGPipeline.from_config(make_config()) as empty:
        generator = use_generator(empty, ScriptedGenerator({"answer": "should not be used"}))
        result = empty.ask("Anything?", strategy="bm25")
    assert result.status is AnswerStatus.ABSTAINED
    assert result.reason == "no_evidence"
    assert generator.requests == []
    assert result.usage.llm_calls == 0


def test_model_abstention_and_uncited_answers_are_not_reported_as_grounded(
    pipeline: RAGPipeline,
) -> None:
    use_generator(pipeline, ScriptedGenerator({"answer": ABSTAIN_TOKEN}))
    abstained = pipeline.ask(QUESTION)
    assert (abstained.status, abstained.reason) == (
        AnswerStatus.ABSTAINED,
        "insufficient_evidence",
    )
    assert abstained.citations == ()
    assert abstained.evidence  # what was retrieved is still reported

    use_generator(pipeline, ScriptedGenerator({"answer": "It retries 3 times."}))
    uncited = pipeline.ask(QUESTION)
    assert (uncited.status, uncited.reason) == (AnswerStatus.PARTIAL, "answer_without_citations")
    assert uncited.grounded is False

    use_generator(pipeline, ScriptedGenerator({"answer": "It retries 3 times [E42]."}))
    invented = pipeline.ask(QUESTION)
    assert invented.status is AnswerStatus.PARTIAL
    assert invented.quality.citation_integrity is False
    assert invented.quality.citation_issues == ("E42: label not in evidence",)


def test_generation_request_carries_evidence_and_configured_sampling(
    pipeline: RAGPipeline,
) -> None:
    generator = use_generator(pipeline, ScriptedGenerator({"answer": "3 times [E1]."}))
    pipeline.ask(QUESTION)
    request: GenerationRequest = generator.requests[0]
    assert request.question == QUESTION
    assert [item.label for item in request.evidence] == [
        f"E{number}" for number in range(1, len(request.evidence) + 1)
    ]
    assert all(f'label="{item.label}"' in request.prompt for item in request.evidence)
    assert request.temperature == pipeline.config.generation.temperature
    assert request.seed == pipeline.config.generation.seed
    assert request.max_output_tokens == pipeline.config.generation.max_output_tokens


# --------------------------------------------------------------------------- advanced


def test_advanced_runs_rewrite_multi_query_fusion_rerank_and_expansion(
    pipeline: RAGPipeline,
) -> None:
    result = pipeline.ask(QUESTION, strategy="advanced")
    assert kinds(result) == [
        "transform:rule-keywords",
        "retrieve:hybrid",
        "retrieve:hybrid",
        "fuse:multi-query-rrf",
        "rerank:lexical",
        "assemble:context",
        "generate:answer",
        "validate:citations",
        "terminate:completed",
    ]
    assert result.usage.retrieval_calls == 2
    assert result.usage.rerank_calls == 1
    assert result.usage.llm_calls == 1  # rule-based rewriting costs no model call
    assert result.status is AnswerStatus.ANSWERED


def test_advanced_ablations_remove_exactly_one_stage(pipeline: RAGPipeline) -> None:
    no_rewrite = pipeline.ask(QUESTION, strategy="advanced", params={"rewrite": "none"})
    assert [k for k in kinds(no_rewrite) if k.startswith(("transform", "retrieve", "fuse"))] == [
        "retrieve:hybrid"
    ]
    no_rerank = pipeline.ask(QUESTION, strategy="advanced", params={"rerank": "none"})
    assert not any(kind.startswith("rerank") for kind in kinds(no_rerank))
    assert no_rerank.usage.rerank_calls == 0
    mmr = pipeline.ask(QUESTION, strategy="advanced", params={"rerank": "mmr"})
    assert "rerank:mmr" in kinds(mmr)


def test_advanced_parent_expansion_returns_whole_sections(
    make_config: Callable[..., PipelineConfig], demo_root: Path
) -> None:
    # Small chunks so that the "Retry policy" section spans several of them.
    config = make_config(chunking={"chunk_tokens": 40, "overlap_tokens": 0})
    with RAGPipeline.from_config(config) as small:
        small.ingest([demo_root / "documents"])
        expanded = small.ask(QUESTION, strategy="advanced", params={"parent_expansion": True})
        plain = small.ask(QUESTION, strategy="advanced", params={"parent_expansion": False})
    section = next(e for e in expanded.evidence if e.span.heading_path[-1:] == ("Retry policy",))
    # One evidence item now holds both paragraphs of the section...
    assert "up to 3 times" in section.text
    assert "Retry-After" in section.text
    # ...which no single small chunk does.
    assert not any("up to 3 times" in e.text and "Retry-After" in e.text for e in plain.evidence)
    assert section.chunk_id in {e.chunk_id for e in plain.evidence}  # same child chunk is cited


def test_advanced_compression_shortens_evidence_but_keeps_provenance(
    pipeline: RAGPipeline,
) -> None:
    compressed = pipeline.ask(
        QUESTION, strategy="advanced", params={"compress": True, "parent_expansion": False}
    )
    chunks = {
        c.chunk_id: c
        for c in pipeline.toolbox.index.get_chunks([item.chunk_id for item in compressed.evidence])
    }
    for item in compressed.evidence:
        original = chunks[item.chunk_id]
        assert item.span == original.span
        for line in item.text.splitlines():
            assert line in original.text


def test_advanced_llm_rewrite_uses_the_model_and_counts_the_call(pipeline: RAGPipeline) -> None:
    generator = use_generator(
        pipeline,
        ScriptedGenerator(
            {"rewrite": "gateway retry attempts\nupstream request retries", "answer": "3 [E1]."}
        ),
    )
    result = pipeline.ask(QUESTION, strategy="advanced", params={"rewrite": "llm", "variants": 2})
    assert generator.purposes() == ["rewrite", "answer"]
    assert result.usage.llm_calls == 2
    assert result.usage.retrieval_calls == 3  # original + two rewrites
    assert "transform:llm-multi-query" in kinds(result)
    assert create_strategy("advanced", {"rewrite": "llm"}).llm_steps == ("rewrite", "answer")


def test_strategy_parameters_are_validated() -> None:
    with pytest.raises(StrategyError, match="takes no parameters"):
        create_strategy("hybrid", {"top": 3})
    with pytest.raises(StrategyError, match=r"invalid parameters for strategy 'advanced'.*rewrite"):
        create_strategy("advanced", {"rewrite": "magic"})
    with pytest.raises(StrategyError, match="invalid parameters"):
        create_strategy("advanced", {"unknown": True})
    names = [info.name for info in list_strategies()]
    assert {"naive", "bm25", "hybrid", "advanced"} <= set(names)
