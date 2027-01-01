"""Prometheus metrics for answered queries (``telemetry`` extra).

Labels are limited to strategy, status and component names, all of which come
from small fixed sets. Query text, ids and user data are never used as labels.
"""

from __future__ import annotations

from typing import Any

from ragforge.contracts.errors import MissingExtraError
from ragforge.contracts.models import AnswerResult

_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)


class PrometheusMetrics:
    """Collects metrics in its own registry.

    Use :meth:`observe` as a pipeline or service observer and :meth:`render`
    to serve the exposition format.
    """

    def __init__(self, registry: Any | None = None) -> None:
        try:
            import prometheus_client as prom
        except ImportError as exc:
            raise MissingExtraError("Prometheus metrics", "telemetry") from exc
        self._prom = prom
        self.registry = registry or prom.CollectorRegistry()
        self.queries = prom.Counter(
            "ragforge_queries_total",
            "Finished queries by strategy and final status.",
            ["strategy", "status"],
            registry=self.registry,
        )
        self.latency = prom.Histogram(
            "ragforge_query_duration_seconds",
            "End-to-end query duration.",
            ["strategy"],
            buckets=_LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.component = prom.Histogram(
            "ragforge_component_duration_seconds",
            "Time spent per pipeline component within a query.",
            ["component"],
            buckets=_LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.llm_calls = prom.Counter(
            "ragforge_llm_calls_total", "Model calls made.", ["strategy"], registry=self.registry
        )
        self.tokens = prom.Counter(
            "ragforge_tokens_total",
            "Prompt and completion tokens (provider counts or estimates).",
            ["kind"],
            registry=self.registry,
        )
        self.retrievals = prom.Counter(
            "ragforge_retrieval_calls_total",
            "Retrieval calls made.",
            ["strategy"],
            registry=self.registry,
        )

    def observe(self, result: AnswerResult) -> None:
        strategy = result.strategy
        self.queries.labels(strategy=strategy, status=result.status.value).inc()
        self.latency.labels(strategy=strategy).observe(result.latency_ms / 1000.0)
        for component, elapsed in result.timings_ms.items():
            self.component.labels(component=component).observe(elapsed / 1000.0)
        self.llm_calls.labels(strategy=strategy).inc(result.usage.llm_calls)
        self.retrievals.labels(strategy=strategy).inc(result.usage.retrieval_calls)
        self.tokens.labels(kind="prompt").inc(result.usage.prompt_tokens)
        self.tokens.labels(kind="completion").inc(result.usage.completion_tokens)

    def render(self) -> tuple[bytes, str]:
        """Exposition payload and its content type."""
        payload: bytes = self._prom.generate_latest(self.registry)
        return payload, str(self._prom.CONTENT_TYPE_LATEST)
