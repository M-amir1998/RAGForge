"""The default HTTP transport against a real local server on an ephemeral port."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar

import pytest

from ragforge.contracts.errors import (
    ConfigError,
    MalformedResponseError,
    ProviderError,
    ProviderTimeoutError,
)
from ragforge.contracts.generation import GenerationPurpose, GenerationRequest
from ragforge.generation import OllamaGenerator, UrllibTransport


class _Handler(BaseHTTPRequestHandler):
    release: ClassVar[threading.Event] = threading.Event()
    received: ClassVar[list[dict[str, Any]]] = []

    def log_message(self, *args: Any) -> None:  # keep test output quiet
        return

    def _send(self, status: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._send(200, json.dumps({"models": [{"name": "tiny:1"}]}).encode())

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        _Handler.received.append(
            {"path": self.path, "payload": payload, "auth": self.headers.get("Authorization")}
        )
        if self.path == "/api/chat":
            body = {"message": {"content": "pong"}, "prompt_eval_count": 3, "eval_count": 1}
            self._send(200, json.dumps(body).encode())
        elif self.path == "/busy":
            self._send(503, b'{"error": "overloaded,\n try later"}')
        elif self.path == "/missing":
            self._send(404, b'{"error": "model not found"}')
        elif self.path == "/text":
            self._send(200, b"<html>not json</html>", "text/html")
        elif self.path == "/array":
            self._send(200, b"[1, 2, 3]")
        elif self.path == "/slow":
            _Handler.release.wait(timeout=5)
            self._send(200, b"{}")
        else:
            self._send(200, json.dumps({"echo": payload}).encode())


@pytest.fixture
def server() -> Iterator[str]:
    _Handler.received.clear()
    _Handler.release.clear()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        _Handler.release.set()
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_round_trip_sends_json_and_custom_headers(server: str) -> None:
    body = UrllibTransport().request_json(
        "POST", f"{server}/echo", payload={"text": "héllo"}, headers={"Authorization": "Bearer t"}
    )
    assert body == {"echo": {"text": "héllo"}}
    assert _Handler.received[0]["auth"] == "Bearer t"
    assert UrllibTransport().request_json("GET", f"{server}/api/tags") == {
        "models": [{"name": "tiny:1"}]
    }


def test_http_errors_carry_status_retryability_and_a_short_detail(server: str) -> None:
    transport = UrllibTransport()
    with pytest.raises(ProviderError) as busy:
        transport.request_json("POST", f"{server}/busy", payload={})
    assert (busy.value.status, busy.value.retryable) == (503, True)
    assert "overloaded, try later" in str(busy.value)  # single line
    with pytest.raises(ProviderError) as missing:
        transport.request_json("POST", f"{server}/missing", payload={})
    assert (missing.value.status, missing.value.retryable) == (404, False)


def test_non_json_bodies_timeouts_and_bad_urls(server: str) -> None:
    transport = UrllibTransport()
    with pytest.raises(MalformedResponseError, match="invalid JSON"):
        transport.request_json("POST", f"{server}/text", payload={})
    with pytest.raises(MalformedResponseError, match="not an object"):
        transport.request_json("POST", f"{server}/array", payload={})
    with pytest.raises(ProviderTimeoutError, match=r"within 0\.2s"):
        transport.request_json("POST", f"{server}/slow", payload={}, timeout=0.2)
    with pytest.raises(ConfigError):
        transport.request_json("GET", "file:///etc/hosts")


def test_connection_refused_is_a_retryable_provider_error() -> None:
    with pytest.raises(ProviderError) as info:
        UrllibTransport().request_json("GET", "http://127.0.0.1:9/", timeout=2)
    assert info.value.retryable is True


def test_ollama_adapter_end_to_end_against_a_fake_server(server: str) -> None:
    """Wire-level check of the adapter. This is a stand-in HTTP server, not Ollama."""
    generator = OllamaGenerator("tiny:1", base_url=server)
    response = generator.generate(
        GenerationRequest(purpose=GenerationPurpose.ANSWER, system="s", prompt="ping")
    )
    assert response.text == "pong"
    assert (response.prompt_tokens, response.completion_tokens) == (3, 1)
    assert _Handler.received[0]["path"] == "/api/chat"
    assert _Handler.received[0]["payload"]["stream"] is False
    assert generator.installed_models() == ["tiny:1"]
