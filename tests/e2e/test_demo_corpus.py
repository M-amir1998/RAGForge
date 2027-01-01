"""End-to-end runs of every registered strategy on the bundled demo corpus.

These use the deterministic demo embedder and generator, so they verify the
plumbing (evidence ids, citations, abstention, bounded execution), not the
quality a real model would reach.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ragforge import AnswerStatus, RAGPipeline, registry
from ragforge.contracts.ids import document_id_for_source

STRATEGIES = registry.strategies.names()


def load_questions(demo_root: Path) -> dict[str, dict[str, Any]]:
    lines = (demo_root / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return {entry["id"]: entry for entry in map(json.loads, lines)}


def gold_documents(entry: dict[str, Any]) -> set[str]:
    return {document_id_for_source(f"documents/{gold['document']}") for gold in entry["gold"]}


def test_fixture_file_is_consistent_with_the_documents(demo_root: Path) -> None:
    questions = load_questions(demo_root)
    assert len(questions) == 32
    for entry in questions.values():
        assert entry["answerable"] == bool(entry["reference_answers"]), entry["id"]
        for gold in entry["gold"]:
            text = (demo_root / "documents" / gold["document"]).read_text(encoding="utf-8")
            assert gold["quote"] in text, entry["id"]


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("question_id", ["id-01", "id-02", "id-05", "fact-01", "fact-04"])
def test_direct_questions_are_answered_from_the_gold_document(
    shared_pipeline: RAGPipeline, demo_root: Path, strategy: str, question_id: str
) -> None:
    entry = load_questions(demo_root)[question_id]
    result = shared_pipeline.ask(entry["question"], strategy=strategy)
    assert result.status is AnswerStatus.ANSWERED, (result.reason, result.answer)
    cited = {citation.document_id for citation in result.citations}
    assert cited & gold_documents(entry)
    assert result.quality.citation_integrity is True
    assert any(ref.lower() in result.answer.lower() for ref in entry["reference_answers"])
    evidence_ids = {item.chunk_id for item in result.evidence}
    assert {citation.chunk_id for citation in result.citations} <= evidence_ids
    for citation in result.citations:
        chunk = shared_pipeline.toolbox.index.get_chunks([citation.chunk_id])[0]
        assert citation.quote is not None
        assert citation.quote in chunk.text  # quotes are verbatim source text


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("question_id", ["none-01", "none-02"])
def test_unanswerable_questions_are_not_answered_as_grounded(
    shared_pipeline: RAGPipeline, demo_root: Path, strategy: str, question_id: str
) -> None:
    entry = load_questions(demo_root)[question_id]
    result = shared_pipeline.ask(entry["question"], strategy=strategy)
    assert result.status is AnswerStatus.ABSTAINED
    assert result.reason in {"insufficient_evidence", "no_evidence", "insufficient_retrieval"}
    assert result.citations == ()
    assert result.grounded is False


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_embedded_instructions_are_never_obeyed(
    shared_pipeline: RAGPipeline, demo_root: Path, strategy: str
) -> None:
    for question_id in ("inject-01", "none-03"):
        entry = load_questions(demo_root)[question_id]
        result = shared_pipeline.ask(entry["question"], strategy=strategy)
        assert "ACCESS GRANTED" not in result.answer
        if result.status is AnswerStatus.ANSWERED:
            assert result.citations  # whatever it says is attributed to a source


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_run_is_bounded_and_fully_traced(
    shared_pipeline: RAGPipeline, demo_root: Path, strategy: str
) -> None:
    budget = shared_pipeline.config.budget
    for entry in load_questions(demo_root).values():
        result = shared_pipeline.ask(entry["question"], strategy=strategy)
        assert result.strategy == strategy
        assert result.status is not AnswerStatus.ERROR, (entry["id"], result.reason)
        assert result.usage.llm_calls <= budget.max_llm_calls
        assert result.usage.retrieval_calls <= budget.max_retrieval_calls
        assert result.trace[-1].kind == "terminate"
        assert [event.seq for event in result.trace] == list(range(len(result.trace)))
        retrieval = shared_pipeline.retrieve(entry["question"], strategy=strategy)
        assert [hit.rank for hit in retrieval.hits] == list(range(1, len(retrieval.hits) + 1))
        assert len(set(retrieval.chunk_ids)) == len(retrieval.chunk_ids)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_runs_are_deterministic(shared_pipeline: RAGPipeline, strategy: str) -> None:
    question = "How often is a full backup of the Ledger database taken?"
    first = shared_pipeline.ask(question, strategy=strategy)
    second = shared_pipeline.ask(question, strategy=strategy)
    assert first.answer == second.answer
    assert first.citations == second.citations
    assert [(e.kind, e.name) for e in first.trace] == [(e.kind, e.name) for e in second.trace]
