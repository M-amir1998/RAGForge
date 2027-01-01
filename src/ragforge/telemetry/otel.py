"""OpenTelemetry export of a finished run (``telemetry`` extra).

RAGForge records its own lightweight trace in every ``AnswerResult``. This
adapter replays that trace as OpenTelemetry spans after the run: one parent
span per query and one child span per timed step (retrieval, rerank, model
call, tool call). Untimed events (decisions, validation, termination) become
span events on the parent. Span attributes carry ids, counts and timings;
text content is present only if the pipeline was configured to record it.
"""

from __future__ import annotations

from typing import Any

from ragforge.contracts.errors import MissingExtraError
from ragforge.contracts.models import AnswerResult, AnswerStatus

_SCALARS = (str, bool, int, float)


def _attributes(data: dict[str, Any], prefix: str = "ragforge.") -> dict[str, Any]:
    """OpenTelemetry accepts scalars and homogeneous lists; stringify the rest."""
    attributes: dict[str, Any] = {}
    for key, value in data.items():
        if value is None:
            continue
        string_list = isinstance(value, list) and all(isinstance(item, str) for item in value)
        if isinstance(value, _SCALARS) or string_list:
            attributes[prefix + key] = value
        else:
            attributes[prefix + key] = str(value)
    return attributes


class OpenTelemetryExporter:
    """Observer that turns answers into spans on the given tracer."""

    def __init__(self, tracer: Any | None = None) -> None:
        try:
            from opentelemetry import trace
        except ImportError as exc:
            raise MissingExtraError("OpenTelemetry tracing", "telemetry") from exc
        self._trace = trace
        self._tracer = tracer or trace.get_tracer("ragforge")

    def observe(self, result: AnswerResult, *, end_time_ns: int | None = None) -> None:
        import time

        end_ns = end_time_ns if end_time_ns is not None else time.time_ns()
        start_ns = end_ns - int(result.latency_ms * 1e6)

        def at(milliseconds: float) -> int:
            return start_ns + int(milliseconds * 1e6)

        parent = self._tracer.start_span(
            "ragforge.ask",
            start_time=start_ns,
            attributes={
                "ragforge.run_id": result.run_id,
                "ragforge.strategy": result.strategy,
                "ragforge.status": result.status.value,
                "ragforge.termination": result.termination,
                "ragforge.llm_calls": result.usage.llm_calls,
                "ragforge.retrieval_calls": result.usage.retrieval_calls,
                "ragforge.citations": len(result.citations),
            },
        )
        context = self._trace.set_span_in_context(parent)
        for event in result.trace:
            elapsed = event.data.get("elapsed_ms")
            name = f"ragforge.{event.kind}.{event.name}"
            if isinstance(elapsed, int | float):
                child = self._tracer.start_span(
                    name,
                    context=context,
                    start_time=at(max(event.at_ms - float(elapsed), 0.0)),
                    attributes=_attributes(event.data),
                )
                child.end(end_time=at(event.at_ms))
            else:
                parent.add_event(
                    name, attributes=_attributes(event.data), timestamp=at(event.at_ms)
                )
        if result.status is AnswerStatus.ERROR:
            parent.set_status(self._trace.Status(self._trace.StatusCode.ERROR, result.reason or ""))
        parent.end(end_time=end_ns)
