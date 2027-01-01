"""Start the HTTP service with uvicorn (used by ``ragforge serve``)."""

from __future__ import annotations

import os

from ragforge.config.schema import PipelineConfig
from ragforge.contracts.errors import MissingExtraError
from ragforge.orchestration.pipeline import RAGPipeline
from ragforge.serving.app import ServiceSettings, create_app

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def settings_from_environment() -> ServiceSettings:
    """Service limits from ``RAGFORGE_SERVE_*`` variables (all optional)."""
    env = os.environ
    return ServiceSettings(
        max_concurrency=int(env.get("RAGFORGE_SERVE_CONCURRENCY", "2")),
        max_waiting=int(env.get("RAGFORGE_SERVE_MAX_WAITING", "8")),
        request_timeout=float(env.get("RAGFORGE_SERVE_TIMEOUT", "120")),
        api_token=env.get("RAGFORGE_API_TOKEN") or None,
    )


def run_server(config: PipelineConfig, *, host: str = "127.0.0.1", port: int = 8000) -> int:
    """Open the index and serve until interrupted. One process, one worker."""
    try:
        import uvicorn
    except ImportError as exc:
        raise MissingExtraError("the HTTP API", "serve") from exc
    settings = settings_from_environment()
    pipeline = RAGPipeline.open(config)
    metrics_body = None
    observers = []
    try:
        from ragforge.telemetry.prometheus import PrometheusMetrics

        metrics = PrometheusMetrics()
        observers.append(metrics.observe)
        metrics_body = metrics.render
    except MissingExtraError:
        pass  # metrics are optional; the service works without the telemetry extra
    app = create_app(pipeline, settings, observers=tuple(observers), metrics_body=metrics_body)
    uvicorn.run(app, host=host, port=port, workers=1, log_level="info", access_log=False)
    return 0
