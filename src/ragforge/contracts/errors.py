"""Typed error hierarchy.

Every error RAGForge raises on purpose derives from :class:`RAGForgeError`, so
callers can catch one base class at an integration boundary and still branch
on the specific failure when they need to.
"""

from __future__ import annotations


class RAGForgeError(Exception):
    """Base class for all errors raised deliberately by RAGForge."""


class ConfigError(RAGForgeError):
    """A configuration file or object is invalid or has an unsupported schema."""


class MissingExtraError(RAGForgeError):
    """An optional dependency is required but not installed."""

    def __init__(self, feature: str, extra: str) -> None:
        self.feature = feature
        self.extra = extra
        super().__init__(
            f"{feature} needs an optional dependency that is not installed. "
            f'Install it with: pip install "ragforge-amir[{extra}]"'
        )


class IngestionError(RAGForgeError):
    """A document could not be loaded or parsed."""


class UnsupportedDocumentError(IngestionError):
    """The file type is not supported by any registered loader."""


class DocumentTooLargeError(IngestionError):
    """The document exceeds a configured size limit."""


class UnsafePathError(IngestionError):
    """A path escapes the allowed root or is otherwise unsafe to read."""


class LimitExceededError(RAGForgeError):
    """A configured hard limit (documents, chunks, request size...) was hit."""


class IndexStateError(RAGForgeError):
    """The index is missing, corrupt, or in a state that forbids the operation."""


class IndexCompatibilityError(IndexStateError):
    """The stored index was built with an incompatible schema, model or chunker."""


class EmbeddingError(RAGForgeError):
    """An embedder returned vectors that are unusable."""


class DimensionMismatchError(EmbeddingError):
    """A vector does not have the dimensionality the index was created with."""


class ProviderError(RAGForgeError):
    """A generation or embedding provider failed.

    ``retryable`` tells the retry policy whether another attempt can help
    (timeouts, connection resets, HTTP 429/5xx) or not (bad request, auth).
    """

    def __init__(self, message: str, *, retryable: bool = False, status: int | None = None) -> None:
        self.retryable = retryable
        self.status = status
        super().__init__(message)


class ProviderTimeoutError(ProviderError):
    """A provider call exceeded its timeout."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=True)


class MalformedResponseError(ProviderError):
    """A provider answered with a payload that does not match its contract."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=False)


class ReplayMissError(ProviderError):
    """The replay generator has no recorded response for a request."""

    def __init__(self, request_key: str) -> None:
        self.request_key = request_key
        super().__init__(f"no recorded response for request {request_key}", retryable=False)


class BudgetExceededError(RAGForgeError):
    """A run budget (model calls, retrievals, tokens, wall time) is exhausted."""

    def __init__(self, resource: str, limit: float) -> None:
        self.resource = resource
        self.limit = limit
        super().__init__(f"budget exhausted: {resource} (limit {limit:g})")


class OperationCancelledError(RAGForgeError):
    """The caller cancelled the run."""


class StrategyError(RAGForgeError):
    """A strategy is misconfigured or unknown."""


class EvaluationError(RAGForgeError):
    """A benchmark, dataset or metric could not be evaluated."""
