"""Pipeline behaviour against real local storage (SQLite in a temp directory)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from ragforge import (
    AnswerStatus,
    Budget,
    CancellationToken,
    Document,
    PipelineConfig,
    RAGPipeline,
    registry,
)
from ragforge.contracts.errors import (
    ConfigError,
    IndexCompatibilityError,
    IndexStateError,
    LimitExceededError,
    ProviderError,
    ProviderTimeoutError,
    StrategyError,
)
from tests.helpers import ScriptedGenerator

QUESTION = "How many times does the Gateway retry a failed upstream request?"


def write(directory: Path, name: str, text: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def test_index_survives_a_restart_and_is_not_re_embedded(
    make_config: Callable[..., PipelineConfig], demo_root: Path
) -> None:
    config = make_config()
    with RAGPipeline.from_config(config) as first:
        first.ingest([demo_root / "documents"])
        expected = first.retrieve(QUESTION, retriever="hybrid").chunk_ids
        manifest = first.manifest
        answer = first.ask(QUESTION).answer

    with RAGPipeline.open(config) as second:
        embedder = second.toolbox.index.embedder
        calls: list[int] = []
        original = embedder.embed_documents
        embedder.embed_documents = lambda texts: calls.append(len(texts)) or original(texts)  # type: ignore[method-assign]
        assert second.manifest == manifest
        assert second.retrieve(QUESTION, retriever="hybrid").chunk_ids == expected
        assert second.ask(QUESTION).answer == answer
        assert calls == []
        citation = second.ask(QUESTION).citations[0]
        assert citation.index_version == manifest.content_version


def test_open_requires_an_existing_index(make_config: Callable[..., PipelineConfig]) -> None:
    with pytest.raises(IndexStateError, match="no index found"):
        RAGPipeline.open(make_config())


def test_changed_embedding_settings_are_refused(
    make_config: Callable[..., PipelineConfig], demo_root: Path
) -> None:
    with RAGPipeline.from_config(make_config()) as pipeline:
        pipeline.ingest([demo_root / "documents" / "gateway.md"])
    with pytest.raises(IndexCompatibilityError, match="different embedding model"):
        RAGPipeline.open(make_config(embedding={"dimension": 128}))
    with pytest.raises(IndexCompatibilityError, match="different chunking settings"):
        RAGPipeline.open(make_config(chunking={"chunk_tokens": 64}))


def test_incremental_update_delete_and_prune(
    make_config: Callable[..., PipelineConfig], tmp_path: Path
) -> None:
    corpus = tmp_path / "corpus"
    write(corpus, "a.md", "# A\n\nThe limit is 5 requests.")
    write(corpus, "b.md", "# B\n\nBackups run nightly.")
    with RAGPipeline.from_config(make_config()) as pipeline:
        first = pipeline.ingest([corpus])
        assert len(first.added) == 2

        write(corpus, "a.md", "# A\n\nThe limit is 9 requests.")
        (corpus / "b.md").unlink()
        write(corpus, "c.md", "# C\n\nLeases last 30 seconds.")
        second = pipeline.ingest([corpus], prune=True)

        assert len(second.updated) == 1
        assert len(second.added) == 1
        assert len(second.deleted) == 1
        sources = {v.source for v in pipeline.corpus_manifest().documents}
        assert sources == {"corpus/a.md", "corpus/c.md"}
        assert (
            pipeline.retrieve("limit requests", retriever="bm25")
            .hits[0]
            .chunk.text.endswith("9 requests.")
        )
        assert pipeline.retrieve("backups nightly", retriever="bm25").hits == ()
        report = pipeline.delete([second.added[0], "unknown-id"])
        assert report.deleted == (second.added[0],)
        assert len(report.failures) == 1
        assert pipeline.manifest.document_count == 1


def test_ingest_reports_bad_files_and_still_ingests_the_rest(
    make_config: Callable[..., PipelineConfig], tmp_path: Path
) -> None:
    corpus = tmp_path / "corpus"
    write(corpus, "good.md", "# Good\n\nThe good document.")
    write(corpus, "empty.txt", "   \n")
    write(corpus, "image.png", "not really an image")
    (corpus / "binary.txt").write_bytes(b"\xff\xfe\xfd")
    write(corpus, "big.md", "x" * 500)
    with RAGPipeline.from_config(make_config(limits={"max_file_bytes": 200})) as pipeline:
        report = pipeline.ingest([corpus, tmp_path / "missing-dir"])
    assert len(report.added) == 1
    failures = {Path(f.source).name: f.error_type for f in report.failures}
    assert failures == {
        "missing-dir": "IngestionError",
        "empty.txt": "IngestionError",
        "image.png": "UnsupportedDocumentError",
        "binary.txt": "IngestionError",
        "big.md": "DocumentTooLargeError",
    }
    assert not report.ok


def test_programmatic_documents_metadata_and_filters(
    make_config: Callable[..., PipelineConfig],
) -> None:
    documents = [
        Document(
            document_id="runbook-eu",
            text="Restart the gateway with care.",
            source="memory:runbook-eu",
            metadata={"region": "eu"},
        ),
        Document(
            document_id="runbook-us",
            text="Restart the gateway quickly.",
            source="memory:runbook-us",
            metadata={"region": "us"},
        ),
    ]
    with RAGPipeline.from_config(make_config()) as pipeline:
        report = pipeline.ingest_documents(documents)
        assert report.added == ("runbook-eu", "runbook-us")
        for retriever in ("bm25", "dense", "hybrid"):
            hits = pipeline.retrieve(
                "restart gateway", retriever=retriever, filters={"region": "us"}
            ).hits
            assert [hit.chunk.document_id for hit in hits] == ["runbook-us"], retriever
        assert pipeline.ingest_documents(documents).unchanged == ("runbook-eu", "runbook-us")


def test_invalid_questions_and_strategies_raise(pipeline: RAGPipeline) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        pipeline.ask("   ")
    with pytest.raises(LimitExceededError, match="limit is 2000"):
        pipeline.ask("x" * 2001)
    with pytest.raises(ConfigError, match="unknown strategy 'nope'; available: "):
        pipeline.ask(QUESTION, strategy="nope")
    with pytest.raises(StrategyError, match="unknown retriever"):
        pipeline.retrieve(QUESTION, retriever="sparse-ish")
    with pytest.raises(ValueError, match="k must be positive"):
        pipeline.retrieve(QUESTION, retriever="bm25", k=-1)


def test_unknown_components_fail_at_construction_with_the_available_names(
    make_config: Callable[..., PipelineConfig],
) -> None:
    with pytest.raises(ConfigError, match="unknown embedding provider 'word2vec'; available: "):
        RAGPipeline.from_config(make_config(embedding={"provider": "word2vec"}))
    with pytest.raises(ConfigError, match="unknown generation provider"):
        RAGPipeline.from_config(make_config(generation={"provider": "gpt"}))
    with pytest.raises(ConfigError, match="unknown strategy"):
        RAGPipeline.from_config(make_config(strategy={"name": "telepathy"}))
    with pytest.raises(ConfigError, match=r"generation\.model is required"):
        RAGPipeline.from_config(make_config(generation={"provider": "ollama"}))


def test_provider_failures_become_error_results_with_the_trace(pipeline: RAGPipeline) -> None:
    pipeline.toolbox.generator = ScriptedGenerator({"answer": ProviderTimeoutError("no reply")})
    result = pipeline.ask(QUESTION)
    assert result.status is AnswerStatus.ERROR
    assert result.reason == "ProviderTimeoutError: no reply"
    assert result.termination == "provider_error"
    assert [event.kind for event in result.trace] == ["retrieve", "assemble", "terminate"]
    assert result.usage.llm_calls == 0

    pipeline.toolbox.generator = ScriptedGenerator({"answer": ProviderError("HTTP 500")})
    assert pipeline.ask(QUESTION).reason == "ProviderError: HTTP 500"


def test_exhausted_budgets_abstain_with_a_termination_reason(pipeline: RAGPipeline) -> None:
    no_llm = pipeline.ask(QUESTION, budget=Budget(max_llm_calls=0))
    assert (no_llm.status, no_llm.reason, no_llm.termination) == (
        AnswerStatus.ABSTAINED,
        "budget_exhausted:llm_calls",
        "budget_exhausted",
    )
    tiny_prompt = pipeline.ask(QUESTION, budget=Budget(max_prompt_tokens=5))
    assert tiny_prompt.reason == "budget_exhausted:prompt_tokens"
    one_search = pipeline.ask(QUESTION, strategy="advanced", budget=Budget(max_retrieval_calls=1))
    assert one_search.reason == "budget_exhausted:retrieval_calls"
    assert one_search.usage.retrieval_calls == 1


def test_prompt_larger_than_the_context_window_is_rejected_before_the_call(
    pipeline: RAGPipeline,
) -> None:
    generator = ScriptedGenerator({"answer": "never"}, context_window=64)
    pipeline.toolbox.generator = generator
    result = pipeline.ask(QUESTION)
    assert result.reason == "budget_exhausted:context_window"
    assert generator.requests == []


def test_cancellation_stops_the_run(pipeline: RAGPipeline) -> None:
    token = CancellationToken()
    token.cancel()
    result = pipeline.ask(QUESTION, cancellation=token)
    assert (result.status, result.reason, result.termination) == (
        AnswerStatus.ERROR,
        "cancelled",
        "cancelled",
    )


def test_token_usage_prefers_provider_counts_and_flags_estimates(pipeline: RAGPipeline) -> None:
    estimated = pipeline.ask(QUESTION)
    assert estimated.usage.tokens_estimated is True
    assert estimated.usage.prompt_tokens > 0
    pipeline.toolbox.generator = ScriptedGenerator({"answer": "3 [E1]."}, report_tokens=True)
    reported = pipeline.ask(QUESTION)
    assert reported.usage.tokens_estimated is False
    assert (reported.usage.prompt_tokens, reported.usage.completion_tokens) == (11, 7)


def test_traces_hold_ids_not_content_unless_recording_is_enabled(
    make_config: Callable[..., PipelineConfig], demo_root: Path
) -> None:
    def trace_text(record: bool) -> str:
        config = make_config(
            index={"path": str(Path(make_config().index.path) / f"rec-{record}")},
            privacy={"record_content": record},
        )
        with RAGPipeline.from_config(config) as pipeline:
            pipeline.ingest([demo_root / "documents"])
            result = pipeline.ask(QUESTION)
        return " ".join(str(event.data) for event in result.trace)

    private = trace_text(False)
    assert "Gateway retries" not in private
    assert QUESTION not in private
    recorded = trace_text(True)
    assert QUESTION in recorded
    assert "<evidence label=" in recorded


def test_closed_pipeline_refuses_work_and_close_is_idempotent(
    make_config: Callable[..., PipelineConfig],
) -> None:
    pipeline = RAGPipeline.from_config(make_config())
    generator = ScriptedGenerator({})
    pipeline.toolbox.generator = generator
    pipeline.close()
    pipeline.close()
    assert generator.closed
    with pytest.raises(IndexStateError, match="closed"):
        pipeline.ask(QUESTION)
    with pytest.raises(IndexStateError, match="closed"):
        pipeline.ingest([])


def test_concurrent_queries_give_the_same_answers(pipeline: RAGPipeline) -> None:
    expected = pipeline.ask(QUESTION).answer
    answers: list[str] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            for _ in range(5):
                answers.append(pipeline.ask(QUESTION).answer)
        except BaseException as exc:  # surfaced through the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    assert answers == [expected] * 20


def test_custom_strategy_and_generator_can_be_registered(
    make_config: Callable[..., PipelineConfig], demo_root: Path
) -> None:
    from ragforge.strategies.single_shot import SingleShotStrategy

    registry.strategies.register(
        "bm25-only-test", lambda params: SingleShotStrategy("bm25-only-test", "bm25", "custom")
    )
    registry.generators.register(
        "scripted-test", lambda config: ScriptedGenerator({"answer": "Custom answer [E1]."})
    )
    try:
        config = make_config(
            strategy={"name": "bm25-only-test"}, generation={"provider": "scripted-test"}
        )
        with RAGPipeline.from_config(config) as pipeline:
            pipeline.ingest([demo_root / "documents"])
            result = pipeline.ask(QUESTION)
        assert result.strategy == "bm25-only-test"
        assert result.answer == "Custom answer [E1]."
        with pytest.raises(ValueError, match="already registered"):
            registry.strategies.register("bm25-only-test", lambda params: None)  # type: ignore[arg-type,return-value]
    finally:
        registry.strategies.unregister("bm25-only-test")
        registry.generators.unregister("scripted-test")
