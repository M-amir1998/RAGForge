"""Ollama generation backend (local HTTP API, no extra dependency).

RAGForge never starts Ollama and never pulls a model. If the configured model
is not present, the error says which ``ollama pull`` command the user can run.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from ragforge.contracts.errors import MalformedResponseError, ProviderError
from ragforge.contracts.generation import GenerationRequest, GenerationResponse, GeneratorIdentity
from ragforge.generation.http import (
    HttpTransport,
    UrllibTransport,
    call_with_retry,
    validate_base_url,
)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"


class OllamaGenerator:
    """Chat completion through ``POST /api/chat`` with ``stream: false``.

    ``seed`` and ``temperature`` are forwarded as Ollama options. A fixed seed
    makes runs repeatable on one machine and model build; it is not a
    cross-machine determinism guarantee.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = DEFAULT_OLLAMA_URL,
        context_window: int = 4_096,
        timeout: float = 120.0,
        max_retries: int = 2,
        transport: HttpTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not model:
            raise ProviderError("generation.model is required for the ollama provider")
        self.base_url = validate_base_url(base_url)
        self.context_window = context_window
        self.timeout = timeout
        self.max_retries = max_retries
        self._transport = transport or UrllibTransport()
        self._sleep = sleep
        self.identity = GeneratorIdentity(provider="ollama", model=model, kind="local")

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        options: dict[str, Any] = {
            "temperature": request.temperature,
            "num_predict": request.max_output_tokens,
            "num_ctx": self.context_window,
        }
        if request.seed is not None:
            options["seed"] = request.seed
        payload: dict[str, Any] = {
            "model": self.identity.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.prompt},
            ],
            "options": options,
        }
        if request.json_output:
            payload["format"] = "json"
        started = time.perf_counter()
        try:
            body = call_with_retry(
                lambda: self._transport.request_json(
                    "POST", f"{self.base_url}/api/chat", payload=payload, timeout=self.timeout
                ),
                max_retries=self.max_retries,
                sleep=self._sleep,
            )
        except ProviderError as exc:
            if exc.status == 404:
                raise ProviderError(
                    f"Ollama has no model named {self.identity.model!r}. RAGForge does not "
                    f"download models; run `ollama pull {self.identity.model}` yourself if you "
                    "want to use it.",
                    status=404,
                ) from exc
            raise
        message = body.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise MalformedResponseError("Ollama response has no message.content string")
        return GenerationResponse(
            text=content.strip(),
            model=str(body.get("model") or self.identity.model),
            finish_reason=str(body.get("done_reason") or "stop"),
            prompt_tokens=_optional_count(body.get("prompt_eval_count")),
            completion_tokens=_optional_count(body.get("eval_count")),
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    def installed_models(self) -> list[str]:
        """Names of locally available models (``GET /api/tags``)."""
        body = self._transport.request_json("GET", f"{self.base_url}/api/tags", timeout=10.0)
        models = body.get("models")
        if not isinstance(models, list):
            raise MalformedResponseError("Ollama /api/tags response has no models list")
        return sorted(
            str(item["name"]) for item in models if isinstance(item, dict) and "name" in item
        )

    def close(self) -> None:
        """The HTTP transport holds no persistent connection."""


def _optional_count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
