"""Minimal JSON-over-HTTP transport with typed errors and bounded retries.

Built on the standard library so the core package needs no HTTP dependency.
Providers depend on the :class:`HttpTransport` protocol, which lets tests
inject a fake transport instead of patching sockets.
"""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any, Protocol, TypeVar
from urllib.parse import urlsplit

from ragforge.contracts.errors import (
    ConfigError,
    MalformedResponseError,
    ProviderError,
    ProviderTimeoutError,
)

T = TypeVar("T")

#: HTTP statuses worth retrying: request timeout, too early, rate limit, server errors.
RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024


class HttpTransport(Protocol):
    def request_json(
        self,
        method: str,
        url: str,
        *,
        payload: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 60.0,
    ) -> dict[str, Any]:
        """Send a request and return the decoded JSON object.

        Raises ``ProviderTimeoutError``, ``ProviderError`` (with ``status`` and
        ``retryable`` set) or ``MalformedResponseError``.
        """
        ...


def validate_base_url(url: str) -> str:
    """Accept only http(s) URLs with a host; return the URL without a trailing slash."""
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ConfigError(f"provider URL must be an http(s) URL with a host, got {url!r}")
    return url.rstrip("/")


class UrllibTransport:
    """Default transport. Never follows a redirect to a non-http(s) scheme
    (urllib refuses those) and caps the response size."""

    def request_json(
        self,
        method: str,
        url: str,
        *,
        payload: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 60.0,
    ) -> dict[str, Any]:
        validate_base_url(url)
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=body, method=method)
        request.add_header("Accept", "application/json")
        if body is not None:
            request.add_header("Content-Type", "application/json")
        for name, value in (headers or {}).items():
            request.add_header(name, value)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read(_MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            detail = _error_detail(exc)
            raise ProviderError(
                f"HTTP {exc.code} from provider: {detail}",
                retryable=exc.code in RETRYABLE_STATUS,
                status=exc.code,
            ) from exc
        except TimeoutError as exc:
            raise ProviderTimeoutError(f"provider did not answer within {timeout:g}s") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError | socket.timeout):
                raise ProviderTimeoutError(f"provider did not answer within {timeout:g}s") from exc
            raise ProviderError(f"cannot reach provider: {exc.reason}", retryable=True) from exc
        except OSError as exc:
            raise ProviderError(f"connection to provider failed: {exc}", retryable=True) from exc
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise MalformedResponseError("provider response exceeds the size limit")
        return decode_json_object(raw)


def decode_json_object(raw: bytes) -> dict[str, Any]:
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MalformedResponseError(f"provider returned invalid JSON: {exc}") from exc
    if not isinstance(decoded, dict):
        raise MalformedResponseError("provider returned JSON that is not an object")
    return decoded


def _error_detail(exc: urllib.error.HTTPError) -> str:
    """Short, single-line excerpt of an error body (never logged with headers)."""
    try:
        text = exc.read(2_000).decode("utf-8", errors="replace")
    except OSError:
        return exc.reason if isinstance(exc.reason, str) else "no details"
    return " ".join(text.split())[:300] or "no details"


def call_with_retry(
    operation: Callable[[], T],
    *,
    max_retries: int,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run ``operation``; retry only errors marked retryable, with exponential
    backoff (``base_delay * 2**attempt`` capped at ``max_delay``). The last
    error is re-raised unchanged once attempts are exhausted."""
    attempt = 0
    while True:
        try:
            return operation()
        except ProviderError as exc:
            if not exc.retryable or attempt >= max_retries:
                raise
            sleep(min(max_delay, base_delay * (2**attempt)))
            attempt += 1
