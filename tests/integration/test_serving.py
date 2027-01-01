"""The HTTP service, exercised in-process through the real ASGI app."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from ragforge import PipelineConfig, RAGPipeline
from ragforge._version import __version__
from ragforge.contracts.errors import ProviderError
from ragforge.contracts.generation import GenerationRequest
from ragforge.serving.app import ServiceSettings, create_app
from tests.helpers import ScriptedGenerator

QUESTION = "How often is a full backup of the Ledger database taken?"


@pytest.fixture
def make_client(
    make_config: Callable[..., PipelineConfig], demo_root: Path
) -> Iterator[Callable[..., TestClient]]:
    opened: list[TestClient] = []

    def factory(settings: ServiceSettings | None = None, **kwargs: Any) -> TestClient:
        pipeline = RAGPipeline.from_config(make_config())
        pipeline.ingest([demo_root / "documents"])
        client = TestClient(create_app(pipeline, settings, **kwargs))
        client.__enter__()
        client.pipeline = pipeline  # type: ignore[attr-defined]
        opened.append(client)
        return client

    yield factory
    for client in opened:
        client.__exit__(None, None, None)


def test_health_and_readiness(make_client: Callable[..., TestClient]) -> None:
    client = make_client()
    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "version": __version__}
    ready = client.get("/readyz").json()
    assert ready["status"] == "ready"
    assert ready["index"]["documents"] == 12
    assert ready["index"]["embedding"] == "ragforge/hashing-embedder@v1:384"
    assert ready["generator"]["kind"] == "test"
    assert ready["strategy"] == "hybrid"
    assert (ready["in_flight"], ready["max_concurrency"]) == (0, 2)


def test_query_returns_a_grounded_answer_with_citations(
    make_client: Callable[..., TestClient],
) -> None:
    client = make_client()
    response = client.post("/v1/query", json={"question": QUESTION})
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "answered"
    assert body["grounded"] is True
    assert "every 6 hours" in body["answer"]
    citation = body["citations"][0]
    assert citation["source"] == "documents/ledger.md"
    assert citation["quote"] in (
        client.pipeline.toolbox.index.get_chunks([citation["chunk_id"]])[0].text
    )  # type: ignore[attr-defined]
    assert citation["end"] > citation["start"]
    assert body["index_version"] == client.pipeline.manifest.content_version  # type: ignore[attr-defined]
    assert body["usage"]["llm_calls"] == 1
    assert body["quality"]["citation_integrity"] is True
    assert "evidence" not in body  # only on request
    assert "trace" not in body
    assert response.headers["X-Request-ID"] == body["request_id"]


def test_optional_fields_strategy_selection_and_request_ids(
    make_client: Callable[..., TestClient],
) -> None:
    client = make_client()
    response = client.post(
        "/v1/query",
        json={
            "question": QUESTION,
            "strategy": "advanced",
            "params": {"rerank": "mmr"},
            "include_evidence": True,
            "include_trace": True,
        },
        headers={"X-Request-ID": "client-id-42"},
    )
    body = response.json()
    assert body["strategy"] == "advanced"
    assert body["request_id"] == "client-id-42"
    assert response.headers["X-Request-ID"] == "client-id-42"
    assert body["evidence"][0]["label"] == "E1"
    assert any(event["name"] == "mmr" for event in body["trace"])
    hostile = client.get("/healthz", headers={"X-Request-ID": "bad id\r\nSet-Cookie: x=1"})
    assert hostile.headers["X-Request-ID"] != "bad id\r\nSet-Cookie: x=1"
    assert len(hostile.headers["X-Request-ID"]) == 32
    names = {item["name"] for item in client.get("/v1/strategies").json()}
    assert {"hybrid", "graph", "agentic"} <= names


@pytest.mark.parametrize(
    ("payload", "status", "fragment"),
    [
        ({}, 422, "question"),
        ({"question": ""}, 422, "question"),
        ({"question": "x", "unknown": 1}, 422, "unknown"),
        ({"question": "x", "strategy": "../etc"}, 422, "strategy"),
        ({"question": "x", "strategy": "telepathy"}, 400, "unknown strategy"),
        ({"question": "x", "strategy": "advanced", "params": {"rewrite": "magic"}}, 400, "rewrite"),
        ({"question": "y" * 2500}, 400, "limit is 2000"),
        ({"question": "   "}, 400, "must not be empty"),
    ],
)
def test_invalid_requests_get_one_error_shape(
    make_client: Callable[..., TestClient], payload: dict[str, Any], status: int, fragment: str
) -> None:
    response = make_client().post("/v1/query", json=payload)
    body = response.json()
    assert response.status_code == status
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "request_id"}
    assert body["error"]["code"] == "invalid_request"
    assert fragment in body["error"]["message"]
    assert body["error"]["request_id"] == response.headers["X-Request-ID"]


def test_unknown_routes_wrong_methods_and_large_bodies(
    make_client: Callable[..., TestClient],
) -> None:
    client = make_client(ServiceSettings(max_body_bytes=200))
    missing = client.get("/v1/nope")
    assert (missing.status_code, missing.json()["error"]["code"]) == (404, "not_found")
    wrong = client.get("/v1/query")
    assert (wrong.status_code, wrong.json()["error"]["code"]) == (405, "method_not_allowed")
    large = client.post("/v1/query", json={"question": "z" * 500})
    assert (large.status_code, large.json()["error"]["code"]) == (413, "payload_too_large")
    assert client.post("/v1/ingest", json={"path": "/etc/passwd"}).status_code == 404  # no such API


def test_bearer_token_protects_query_routes_only(make_client: Callable[..., TestClient]) -> None:
    client = make_client(ServiceSettings(api_token="s3cret-token"))
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200
    denied = client.post("/v1/query", json={"question": QUESTION})
    assert (denied.status_code, denied.json()["error"]["code"]) == (401, "unauthorized")
    assert "s3cret-token" not in denied.text
    wrong = client.post(
        "/v1/query", json={"question": QUESTION}, headers={"Authorization": "Bearer nope"}
    )
    assert wrong.status_code == 401
    allowed = client.post(
        "/v1/query", json={"question": QUESTION}, headers={"Authorization": "Bearer s3cret-token"}
    )
    assert allowed.status_code == 200
    assert client.get("/v1/strategies").status_code == 401


def test_provider_failure_maps_to_bad_gateway(make_client: Callable[..., TestClient]) -> None:
    client = make_client()
    client.pipeline.toolbox.generator = ScriptedGenerator(
        {"answer": ProviderError("HTTP 500 upstream")}
    )  # type: ignore[attr-defined]
    response = client.post("/v1/query", json={"question": QUESTION})
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "provider_error"
    assert "HTTP 500 upstream" in response.json()["error"]["message"]


def test_requests_beyond_capacity_are_rejected_not_queued(
    make_client: Callable[..., TestClient],
) -> None:
    client = make_client(ServiceSettings(max_concurrency=1, max_waiting=0))
    entered, release = threading.Event(), threading.Event()

    def slow(request: GenerationRequest) -> str:
        entered.set()
        release.wait(timeout=10)
        return "A full backup is taken every 6 hours [E1]."

    client.pipeline.toolbox.generator = ScriptedGenerator({"answer": slow})  # type: ignore[attr-defined]
    results: list[int] = []
    worker = threading.Thread(
        target=lambda: results.append(
            client.post("/v1/query", json={"question": QUESTION}).status_code
        )
    )
    worker.start()
    assert entered.wait(timeout=10)
    assert client.get("/readyz").json()["in_flight"] == 1
    busy = client.post("/v1/query", json={"question": QUESTION})
    assert (busy.status_code, busy.json()["error"]["code"]) == (503, "overloaded")
    assert client.get("/healthz").status_code == 200  # liveness is unaffected
    release.set()
    worker.join(timeout=10)
    assert results == [200]
    assert client.get("/readyz").json()["in_flight"] == 0


def test_slow_queries_time_out_and_are_cancelled(make_client: Callable[..., TestClient]) -> None:
    client = make_client(ServiceSettings(request_timeout=0.2))
    release = threading.Event()
    finished = threading.Event()

    def slow(request: GenerationRequest) -> str:
        release.wait(timeout=10)
        finished.set()
        return "late [E1]."

    client.pipeline.toolbox.generator = ScriptedGenerator({"answer": slow})  # type: ignore[attr-defined]
    response = client.post("/v1/query", json={"question": QUESTION})
    assert (response.status_code, response.json()["error"]["code"]) == (504, "timeout")
    # The worker is still inside the (slow) model call: its slot stays taken,
    # so timed-out requests cannot pile up beyond the concurrency limit.
    assert client.get("/readyz").json()["in_flight"] == 1
    release.set()
    assert finished.wait(timeout=10)
    for _ in range(200):
        if client.get("/readyz").json()["in_flight"] == 0:
            break
        finished.wait(timeout=0.01)
    assert client.get("/readyz").json()["in_flight"] == 0
    assert client.get("/healthz").status_code == 200


def test_traces_can_be_disabled_and_openapi_is_versioned(
    make_client: Callable[..., TestClient],
) -> None:
    client = make_client(ServiceSettings(allow_trace=False))
    refused = client.post("/v1/query", json={"question": QUESTION, "include_trace": True})
    assert refused.status_code == 400
    schema = client.get("/v1/openapi.json").json()
    assert schema["info"]["version"] == __version__
    assert set(schema["paths"]) == {"/healthz", "/readyz", "/v1/strategies", "/v1/query"}
    assert "QueryRequest" in schema["components"]["schemas"]


def test_metrics_observers_and_shutdown(
    make_config: Callable[..., PipelineConfig], demo_root: Path
) -> None:
    from ragforge.telemetry.prometheus import PrometheusMetrics

    metrics = PrometheusMetrics()
    seen: list[str] = []

    def broken(_: Any) -> None:
        raise RuntimeError("observer bug")

    pipeline = RAGPipeline.from_config(make_config())
    pipeline.ingest([demo_root / "documents"])
    app = create_app(
        pipeline,
        observers=(metrics.observe, lambda result: seen.append(result.status.value), broken),
        metrics_body=metrics.render,
    )
    with TestClient(app) as client:
        assert client.post("/v1/query", json={"question": QUESTION}).status_code == 200
        assert client.post("/v1/query", json={"question": "Who hosts Helios?"}).status_code == 200
        text = client.get("/metrics").text
    assert seen == ["answered", "abstained"]  # a failing observer does not break requests
    assert 'ragforge_queries_total{status="answered",strategy="hybrid"} 1.0' in text
    assert 'ragforge_queries_total{status="abstained",strategy="hybrid"} 1.0' in text
    assert 'ragforge_query_duration_seconds_count{strategy="hybrid"} 2.0' in text
    assert 'ragforge_component_duration_seconds_count{component="retrieval"} 2.0' in text
    assert "Ledger" not in text  # no query text in metrics
    assert pipeline.closed  # the lifespan closed the pipeline on shutdown
