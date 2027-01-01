"""FastAPI application exposing a pipeline over HTTP (``serve`` extra).

Scope and limits, stated plainly:

* One process, one pipeline, one index. No multi-tenancy, no high
  availability, no horizontal scaling. Run one worker: each worker would load
  its own copy of the models and of the in-memory indexes.
* Query-only. There is no ingestion or admin endpoint; indexing is done with
  the CLI or the Python API by the operator.
* Queries run in a bounded pool of threads so that CPU-heavy retrieval and
  generation never block the event loop. Requests beyond the pool and its
  small waiting room are rejected with 503 instead of queueing without limit.
* No TLS. Bind to loopback (the default) or put a reverse proxy that
  terminates TLS and authenticates users in front of it. An optional static
  bearer token protects ``/v1`` routes for simple setups.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import re
import threading
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from ragforge._version import __version__
from ragforge.contracts.errors import ConfigError, LimitExceededError, RAGForgeError, StrategyError
from ragforge.contracts.models import AnswerResult, AnswerStatus
from ragforge.contracts.runtime import CancellationToken
from ragforge.orchestration.pipeline import RAGPipeline
from ragforge.serving.schemas import (
    API_VERSION,
    ErrorResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    ReadyResponse,
)
from ragforge.strategies import list_strategies

logger = logging.getLogger("ragforge.serving")
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
Observer = Callable[[AnswerResult], None]


@dataclass(frozen=True)
class ServiceSettings:
    #: Queries executing at the same time (threads).
    max_concurrency: int = 2
    #: Additional requests allowed to wait for a free thread.
    max_waiting: int = 8
    #: Wall-clock limit per request, seconds. The run is cancelled cooperatively.
    request_timeout: float = 120.0
    #: Largest accepted request body in bytes.
    max_body_bytes: int = 64_000
    #: When set, ``/v1`` routes require ``Authorization: Bearer <token>``.
    api_token: str | None = None
    #: Allow ``include_trace`` in requests (traces can reveal retrieval details).
    allow_trace: bool = True


def _error(code: str, message: str, request_id: str, status: int) -> JSONResponse:
    body = ErrorResponse.model_validate(
        {"error": {"code": code, "message": message, "request_id": request_id}}
    )
    return JSONResponse(body.model_dump(), status_code=status, headers={"X-Request-ID": request_id})


def create_app(
    pipeline: RAGPipeline,
    settings: ServiceSettings | None = None,
    *,
    observers: tuple[Observer, ...] = (),
    metrics_body: Callable[[], tuple[bytes, str]] | None = None,
    close_pipeline: bool = True,
) -> FastAPI:
    """Build the ASGI app around an opened pipeline.

    ``observers`` are called with every finished answer (metrics, tracing).
    ``metrics_body`` enables ``GET /metrics`` and returns ``(payload, content type)``.
    """
    settings = settings or ServiceSettings()
    executor = ThreadPoolExecutor(
        max_workers=settings.max_concurrency, thread_name_prefix="ragforge-query"
    )
    state_lock = threading.Lock()
    state = {"in_flight": 0}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        # Stop accepting work, let running queries finish, then release resources.
        executor.shutdown(wait=True, cancel_futures=True)
        if close_pipeline:
            pipeline.close()

    app = FastAPI(
        title="RAGForge",
        version=__version__,
        description="Query a RAGForge index. Single process, query-only.",
        lifespan=lifespan,
        openapi_url=f"/{API_VERSION}/openapi.json",
        docs_url=f"/{API_VERSION}/docs",
        redoc_url=None,
    )

    def request_id_of(request: Request) -> str:
        value: str = request.state.request_id
        return value

    @app.middleware("http")
    async def envelope(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        supplied = request.headers.get("x-request-id", "")
        request_id = supplied if _REQUEST_ID.match(supplied) else uuid.uuid4().hex
        request.state.request_id = request_id
        declared = request.headers.get("content-length")
        if declared is not None and (
            not declared.isdigit() or int(declared) > settings.max_body_bytes
        ):
            return _error("payload_too_large", "request body is too large", request_id, 413)
        if (
            settings.api_token
            and request.url.path.startswith(f"/{API_VERSION}/")
            and not request.url.path.endswith(("/openapi.json", "/docs"))
        ):
            supplied_token = request.headers.get("authorization", "")
            expected = f"Bearer {settings.api_token}"
            if not hmac.compare_digest(supplied_token.encode(), expected.encode()):
                return _error("unauthorized", "missing or invalid bearer token", request_id, 401)
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'][1:]) or 'body'}: {error['msg']}"
            for error in exc.errors()
        )
        return _error("invalid_request", details, request_id_of(request), 422)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return _error(code, str(exc.detail), request_id, exc.status_code)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
        logger.exception("unhandled error (request %s)", request_id)
        return _error("internal_error", "internal server error", request_id, 500)

    @app.get("/healthz", response_model=HealthResponse, tags=["operations"])
    async def healthz() -> HealthResponse:
        """Liveness: the process is up. Does not touch the index or any provider."""
        return HealthResponse(status="ok", version=__version__)

    @app.get(
        "/readyz",
        response_model=ReadyResponse,
        responses={503: {"model": ErrorResponse}},
        tags=["operations"],
    )
    async def readyz(request: Request) -> Response:
        """Readiness: the index is open and compatible. External generation
        providers are not contacted; their failures surface per query."""
        try:
            manifest = pipeline.manifest
            generator = pipeline.toolbox.generator.identity
        except RAGForgeError as exc:
            return _error("not_ready", str(exc), request_id_of(request), 503)
        if pipeline.closed:
            return _error("not_ready", "the pipeline is closed", request_id_of(request), 503)
        body = ReadyResponse(
            status="ready",
            version=__version__,
            index={
                "documents": manifest.document_count,
                "chunks": manifest.chunk_count,
                "content_version": manifest.content_version,
                "embedding": manifest.embedding.key,
                "dense_backend": manifest.dense_backend,
            },
            generator=generator.model_dump(),
            strategy=pipeline.config.strategy.name,
            in_flight=state["in_flight"],
            max_concurrency=settings.max_concurrency,
        )
        return JSONResponse(body.model_dump())

    @app.get(f"/{API_VERSION}/strategies", tags=["query"])
    async def strategies() -> list[dict[str, Any]]:
        return [
            {"name": info.name, "description": info.description, "llm_steps": list(info.llm_steps)}
            for info in list_strategies()
        ]

    @app.post(
        f"/{API_VERSION}/query",
        response_model=QueryResponse,
        response_model_exclude_none=True,
        responses={code: {"model": ErrorResponse} for code in (400, 401, 413, 422, 502, 503, 504)},
        tags=["query"],
    )
    async def query(payload: QueryRequest, request: Request) -> Response:
        request_id = request_id_of(request)
        if payload.include_trace and not settings.allow_trace:
            return _error("invalid_request", "traces are disabled on this server", request_id, 400)
        with state_lock:
            if state["in_flight"] >= settings.max_concurrency + settings.max_waiting:
                return _error(
                    "overloaded", "too many requests in progress; retry later", request_id, 503
                )
            state["in_flight"] += 1
        token = CancellationToken()
        loop = asyncio.get_running_loop()

        def release(_: object) -> None:
            # The slot is freed when the worker thread really finishes, not when
            # the HTTP request ends: after a timeout the thread may still be
            # inside a model call, and it must keep counting against the limit.
            with state_lock:
                state["in_flight"] -= 1

        future = loop.run_in_executor(
            executor,
            lambda: pipeline.ask(
                payload.question,
                strategy=payload.strategy,
                params=payload.params or None,
                cancellation=token,
            ),
        )
        future.add_done_callback(release)
        try:
            result = await asyncio.wait_for(asyncio.shield(future), settings.request_timeout)
        except TimeoutError:
            token.cancel()  # the worker stops at its next budget check
            return _error("timeout", "the query did not finish in time", request_id, 504)
        except asyncio.CancelledError:
            token.cancel()  # client disconnected or server shutting down
            raise
        except (ValueError, LimitExceededError, ConfigError, StrategyError) as exc:
            return _error("invalid_request", str(exc), request_id, 400)
        except RAGForgeError as exc:
            logger.warning("query failed (request %s): %s", request_id, type(exc).__name__)
            return _error("query_failed", f"{type(exc).__name__}: {exc}", request_id, 500)
        for observer in observers:
            try:
                observer(result)
            except Exception:
                logger.exception("observer failed (request %s)", request_id)
        logger.info(
            "query done request=%s run=%s strategy=%s status=%s latency_ms=%.1f",
            request_id,
            result.run_id,
            result.strategy,
            result.status.value,
            result.latency_ms,
        )
        if result.status is AnswerStatus.ERROR and result.termination == "provider_error":
            return _error(
                "provider_error", result.reason or "generation provider failed", request_id, 502
            )
        body = QueryResponse.from_result(
            result,
            request_id=request_id,
            index_version=pipeline.manifest.content_version,
            include_evidence=payload.include_evidence,
            include_trace=payload.include_trace,
        )
        return JSONResponse(body.model_dump(exclude_none=True))

    if metrics_body is not None:

        @app.get("/metrics", include_in_schema=False)
        async def metrics() -> Response:
            payload, content_type = metrics_body()
            return Response(payload, media_type=content_type)

    return app
