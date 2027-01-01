"""Hosted or self-hosted generation through the OpenAI-compatible
``/chat/completions`` API (OpenAI, vLLM, llama.cpp server, LM Studio, Ollama's
``/v1`` endpoint and others).

Using a hosted endpoint sends the question and the retrieved passages to that
provider and may cost money. It is therefore strictly opt-in: the provider
must be selected in the configuration and the API key is read from the
environment variable named there, never from the config file itself.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping
from typing import Any

from ragforge.contracts.errors import ConfigError, MalformedResponseError, ProviderError
from ragforge.contracts.generation import GenerationRequest, GenerationResponse, GeneratorIdentity
from ragforge.generation.http import (
    HttpTransport,
    UrllibTransport,
    call_with_retry,
    validate_base_url,
)


class OpenAICompatibleGenerator:
    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        api_key_env: str | None = None,
        context_window: int = 8_192,
        timeout: float = 120.0,
        max_retries: int = 2,
        kind: str = "hosted",
        transport: HttpTransport | None = None,
        environ: Mapping[str, str] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not model:
            raise ConfigError("generation.model is required for the openai-compatible provider")
        self.base_url = validate_base_url(base_url)
        self.context_window = context_window
        self.timeout = timeout
        self.max_retries = max_retries
        self._transport = transport or UrllibTransport()
        self._sleep = sleep
        self._api_key: str | None = None
        if api_key_env:
            env = os.environ if environ is None else environ
            self._api_key = env.get(api_key_env) or None
            if self._api_key is None:
                raise ConfigError(
                    f"environment variable {api_key_env} is not set; it must hold the API key "
                    "for the configured generation provider"
                )
        self.identity = GeneratorIdentity(provider="openai-compatible", model=model, kind=kind)

    def __repr__(self) -> str:  # never expose the key through repr/logging
        return (
            f"OpenAICompatibleGenerator(model={self.identity.model!r}, base_url={self.base_url!r})"
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        payload: dict[str, Any] = {
            "model": self.identity.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.prompt},
            ],
            "max_tokens": request.max_output_tokens,
            "temperature": request.temperature,
        }
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.json_output:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        started = time.perf_counter()
        body = call_with_retry(
            lambda: self._transport.request_json(
                "POST",
                f"{self.base_url}/chat/completions",
                payload=payload,
                headers=headers,
                timeout=self.timeout,
            ),
            max_retries=self.max_retries,
            sleep=self._sleep,
        )
        choice = _first_choice(body)
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise MalformedResponseError("response has no choices[0].message.content string")
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        return GenerationResponse(
            text=content.strip(),
            model=str(body.get("model") or self.identity.model),
            finish_reason=str(choice.get("finish_reason") or "stop"),
            prompt_tokens=_count(usage, "prompt_tokens"),
            completion_tokens=_count(usage, "completion_tokens"),
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    def close(self) -> None:
        self._api_key = None


def _first_choice(body: dict[str, Any]) -> dict[str, Any]:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        error = body.get("error")
        if error:
            raise ProviderError(f"provider returned an error object: {str(error)[:300]}")
        raise MalformedResponseError("response has no choices")
    return choices[0]


def _count(usage: Any, key: str) -> int | None:
    value = usage.get(key) if isinstance(usage, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
