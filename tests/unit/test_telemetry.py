from __future__ import annotations

import io
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ragforge import PipelineConfig, RAGPipeline
from ragforge.telemetry import JsonFormatter, configure_logging, redact

QUESTION = "How often is a full backup of the Ledger database taken?"


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("Authorization: Bearer abc.def.ghi", "abc.def.ghi"),
        ("calling with api_key=sk-live-1234567890abcdef", "1234567890abcdef"),
        ("password: hunter2, retrying", "hunter2"),
        ("token=eyJhbGciOiJIUzI1NiJ9 expired", "eyJhbGciOiJIUzI1NiJ9"),
        ("key sk-" + "proj-abcdefghijklmnopqrstuvwx leaked", "ijklmnopqrstuvwx"),
        ("hub token hf_" + "abcdefghijklmnopqrstuvwxyz0123", "efghijklmnopqrstuvwxyz0123"),
    ],
)
def test_redaction_masks_credentials(text: str, secret: str) -> None:
    # The fake tokens above are split so the repository hygiene scan ignores them.
    cleaned = redact(text)
    assert secret not in cleaned
    assert "[REDACTED]" in cleaned


def test_redaction_leaves_ordinary_text_alone() -> None:
    text = "ask run=ab12 strategy=hybrid status=answered latency_ms=12.5 tokens used: 512"
    assert redact(text) == text


def test_json_formatter_emits_one_redacted_object_per_record() -> None:
    record = logging.LogRecord(
        "ragforge.x", logging.WARNING, __file__, 1, "key api_key=%s", ("abc123",), None
    )
    record.run_id = "r-1"
    payload = json.loads(JsonFormatter().format(record))
    assert payload["level"] == "WARNING"
    assert payload["logger"] == "ragforge.x"
    assert payload["message"] == "key api_key=[REDACTED]"
    assert payload["run_id"] == "r-1"
    assert payload["time"].endswith("+00:00")


def test_configure_logging_only_touches_the_ragforge_logger(pipeline: RAGPipeline) -> None:
    root_handlers = list(logging.getLogger().handlers)
    stream = io.StringIO()
    logger = logging.getLogger("ragforge")
    before = (list(logger.handlers), logger.level, logger.propagate)
    try:
        configure_logging(stream=stream)
        handler = configure_logging(stream=stream)  # replacing, not stacking
        assert sum(1 for h in logger.handlers if h is handler) == 1
        assert sum(1 for h in logger.handlers if getattr(h, "_ragforge_handler", False)) == 1
        assert logging.getLogger().handlers == root_handlers
        pipeline.ask(QUESTION)
        lines = [json.loads(line) for line in stream.getvalue().splitlines()]
        ask = next(line for line in lines if line["logger"] == "ragforge.pipeline")
        assert "status=answered" in ask["message"]
        assert "strategy=hybrid" in ask["message"]
        # Default logs carry ids and numbers, not the question or document text.
        assert "Ledger" not in stream.getvalue()
        assert "backup" not in stream.getvalue()
    finally:
        for h in list(logger.handlers):
            if getattr(h, "_ragforge_handler", False):
                logger.removeHandler(h)
        logger.setLevel(before[1])
        logger.propagate = before[2]


def test_library_is_silent_by_default() -> None:
    handlers = logging.getLogger("ragforge").handlers
    assert any(isinstance(handler, logging.NullHandler) for handler in handlers)


def test_pipeline_observers_receive_results_and_cannot_break_queries(
    pipeline: RAGPipeline, caplog: pytest.LogCaptureFixture
) -> None:
    seen: list[str] = []

    def broken(_: Any) -> None:
        raise RuntimeError("observer bug")

    pipeline.add_observer(broken)
    pipeline.add_observer(lambda result: seen.append(result.run_id))
    with caplog.at_level(logging.ERROR, logger="ragforge.pipeline"):
        result = pipeline.ask(QUESTION)
    assert seen == [result.run_id]
    assert "answer observer failed" in caplog.text


def test_prometheus_metrics_use_bounded_labels(pipeline: RAGPipeline) -> None:
    pytest.importorskip("prometheus_client")
    from ragforge.telemetry.prometheus import PrometheusMetrics

    metrics = PrometheusMetrics()
    pipeline.add_observer(metrics.observe)
    pipeline.ask(QUESTION)
    pipeline.ask(QUESTION, strategy="multi-hop")
    pipeline.ask("Which cloud provider hosts the Helios platform?")
    payload, content_type = metrics.render()
    text = payload.decode("utf-8")
    assert content_type.startswith("text/plain")
    assert 'ragforge_queries_total{status="answered",strategy="hybrid"} 1.0' in text
    assert 'ragforge_queries_total{status="answered",strategy="multi-hop"} 1.0' in text
    assert 'ragforge_queries_total{status="abstained",strategy="hybrid"} 1.0' in text
    assert 'ragforge_llm_calls_total{strategy="hybrid"} 2.0' in text
    assert 'ragforge_tokens_total{kind="prompt"}' in text
    labels = {line.split("{")[1].split("}")[0] for line in text.splitlines() if "{" in line}
    names = {part.split("=")[0] for label in labels for part in label.split(",")}
    assert names <= {"strategy", "status", "component", "kind", "le"}


def test_opentelemetry_export_replays_the_trace_as_spans(pipeline: RAGPipeline) -> None:
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from ragforge.telemetry.otel import OpenTelemetryExporter

    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    exporter = OpenTelemetryExporter(provider.get_tracer("test"))

    result = pipeline.ask(QUESTION, strategy="advanced")
    exporter.observe(result)
    spans = {span.name: span for span in memory.get_finished_spans()}
    parent = spans["ragforge.ask"]
    assert parent.attributes["ragforge.strategy"] == "advanced"
    assert parent.attributes["ragforge.status"] == "answered"
    assert parent.attributes["ragforge.run_id"] == result.run_id
    for name in ("ragforge.retrieve.hybrid", "ragforge.rerank.lexical", "ragforge.generate.answer"):
        child = spans[name]
        assert child.parent.span_id == parent.context.span_id
        assert parent.start_time <= child.start_time <= child.end_time <= parent.end_time
    event_names = [event.name for event in parent.events]
    assert "ragforge.assemble.context" in event_names
    assert event_names[-1] == "ragforge.terminate.completed"
    generate = spans["ragforge.generate.answer"]
    assert generate.attributes["ragforge.model"] == "extractive-demo"
    assert "ragforge.prompt" not in generate.attributes  # content recording is off

    failed = pipeline.ask(QUESTION, budget=None, cancellation=_cancelled())
    exporter.observe(failed)
    error_span = memory.get_finished_spans()[-1]
    assert error_span.status.status_code.name == "ERROR"


def _cancelled() -> Any:
    from ragforge import CancellationToken

    token = CancellationToken()
    token.cancel()
    return token


def test_missing_telemetry_extra_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def blocked(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith(("prometheus_client", "opentelemetry")):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    from ragforge.contracts.errors import MissingExtraError
    from ragforge.telemetry.otel import OpenTelemetryExporter
    from ragforge.telemetry.prometheus import PrometheusMetrics

    with pytest.raises(MissingExtraError, match=r"ragforge-amir\[telemetry\]"):
        PrometheusMetrics()
    with pytest.raises(MissingExtraError, match=r"ragforge-amir\[telemetry\]"):
        OpenTelemetryExporter()


def test_unused_fixture_types(make_config: Callable[..., PipelineConfig], tmp_path: Path) -> None:
    """Building a pipeline configures no logging handlers as a side effect."""
    before = list(logging.getLogger("ragforge").handlers)
    with RAGPipeline.from_config(make_config()):
        pass
    assert logging.getLogger("ragforge").handlers == before
