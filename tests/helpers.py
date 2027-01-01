"""Test doubles used across the suite."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from ragforge.contracts.errors import ProviderError
from ragforge.contracts.generation import GenerationRequest, GenerationResponse, GeneratorIdentity
from ragforge.contracts.models import Chunk, EmbeddingIdentity, SourceSpan


def make_chunk(
    chunk_id: str,
    text: str,
    *,
    document_id: str = "doc",
    ordinal: int = 0,
    start: int = 0,
    section_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_hash="hash",
        ordinal=ordinal,
        text=text,
        span=SourceSpan(start=start, end=start + len(text)),
        token_count=len(text.split()),
        source=f"{document_id}.md",
        section_id=section_id,
        metadata=metadata or {},
    )


class FakeClock:
    """Manually advanced monotonic clock."""

    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class ScriptedGenerator:
    """Generator that answers from a script.

    ``script`` maps a purpose name to a reply, a list of replies (consumed in
    order, the last one repeating) or a callable taking the request. An
    exception instance in a list is raised instead of returned.
    """

    def __init__(
        self,
        script: Mapping[str, Any],
        *,
        context_window: int = 100_000,
        report_tokens: bool = False,
    ) -> None:
        self.script = dict(script)
        self.context_window = context_window
        self.report_tokens = report_tokens
        self.requests: list[GenerationRequest] = []
        self.identity = GeneratorIdentity(provider="test", model="scripted", kind="test")
        self.closed = False

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        reply = self.script.get(request.purpose.value)
        if reply is None:
            raise ProviderError(f"no scripted reply for purpose {request.purpose.value}")
        if callable(reply):
            reply = reply(request)
        elif isinstance(reply, list):
            position = sum(1 for r in self.requests if r.purpose is request.purpose) - 1
            reply = reply[min(position, len(reply) - 1)]
        if isinstance(reply, BaseException):
            raise reply
        return GenerationResponse(
            text=str(reply),
            model="scripted",
            prompt_tokens=11 if self.report_tokens else None,
            completion_tokens=7 if self.report_tokens else None,
        )

    def purposes(self) -> list[str]:
        return [request.purpose.value for request in self.requests]

    def close(self) -> None:
        self.closed = True


class FakeTransport:
    """HTTP transport double that records requests and replays responses."""

    def __init__(self, responses: Sequence[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def request_json(
        self,
        method: str,
        url: str,
        *,
        payload: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 60.0,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "method": method,
                "url": url,
                "payload": payload,
                "headers": dict(headers or {}),
                "timeout": timeout,
            }
        )
        response = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        if isinstance(response, BaseException):
            raise response
        return dict(response)


class AxisEmbedder:
    """Embeds text as counts of a few keywords: fully predictable geometry."""

    def __init__(self, keywords: Sequence[str]) -> None:
        self.keywords = list(keywords)
        self.identity = EmbeddingIdentity(
            name="test/axis", revision="1", dimension=len(self.keywords), kind="test"
        )
        self.calls = 0

    def _vector(self, text: str) -> np.ndarray[Any, np.dtype[np.float32]]:
        lowered = text.lower()
        vector = np.array([lowered.count(word) for word in self.keywords], dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else vector

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray[Any, np.dtype[np.float32]]:
        self.calls += 1
        if not texts:
            return np.zeros((0, len(self.keywords)), dtype=np.float32)
        return np.stack([self._vector(text) for text in texts])

    def embed_query(self, text: str) -> np.ndarray[Any, np.dtype[np.float32]]:
        self.calls += 1
        return self._vector(text)

    def close(self) -> None:
        """Nothing to release."""


def no_sleep(_: float) -> None:
    """Sleep replacement for retry tests."""


Sleep = Callable[[float], None]
