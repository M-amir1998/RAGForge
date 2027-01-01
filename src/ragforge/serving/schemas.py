"""Request and response models of the HTTP API (version ``v1``)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ragforge.contracts.models import AnswerResult, MetadataValue

API_VERSION = "v1"


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=20_000)
    #: Name of a registered strategy; the configured one when omitted.
    strategy: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")
    params: dict[str, MetadataValue] = Field(default_factory=dict)
    include_evidence: bool = False
    include_trace: bool = False


class CitationOut(BaseModel):
    label: str
    document_id: str
    chunk_id: str
    source: str
    start: int
    end: int
    heading_path: list[str]
    quote: str | None
    quote_origin: str | None


class EvidenceOut(BaseModel):
    label: str
    document_id: str
    chunk_id: str
    source: str
    text: str


class QueryResponse(BaseModel):
    request_id: str
    run_id: str
    question: str
    answer: str
    status: str
    reason: str | None
    strategy: str
    termination: str
    grounded: bool
    citations: list[CitationOut]
    evidence: list[EvidenceOut] | None = None
    quality: dict[str, Any]
    usage: dict[str, Any]
    latency_ms: float
    index_version: str
    trace: list[dict[str, Any]] | None = None

    @classmethod
    def from_result(
        cls,
        result: AnswerResult,
        *,
        request_id: str,
        index_version: str,
        include_evidence: bool,
        include_trace: bool,
    ) -> QueryResponse:
        return cls(
            request_id=request_id,
            run_id=result.run_id,
            question=result.question,
            answer=result.answer,
            status=result.status.value,
            reason=result.reason,
            strategy=result.strategy,
            termination=result.termination,
            grounded=result.grounded,
            citations=[
                CitationOut(
                    label=c.label,
                    document_id=c.document_id,
                    chunk_id=c.chunk_id,
                    source=c.source,
                    start=c.span.start,
                    end=c.span.end,
                    heading_path=list(c.span.heading_path),
                    quote=c.quote,
                    quote_origin=c.quote_origin,
                )
                for c in result.citations
            ],
            evidence=(
                [
                    EvidenceOut(
                        label=e.label,
                        document_id=e.document_id,
                        chunk_id=e.chunk_id,
                        source=e.source,
                        text=e.text,
                    )
                    for e in result.evidence
                ]
                if include_evidence
                else None
            ),
            quality=result.quality.model_dump(mode="json"),
            usage=result.usage.model_dump(mode="json"),
            latency_ms=round(result.latency_ms, 3),
            index_version=index_version,
            trace=[event.model_dump(mode="json") for event in result.trace]
            if include_trace
            else None,
        )


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    error: ErrorBody


class HealthResponse(BaseModel):
    status: str
    version: str


class ReadyResponse(BaseModel):
    status: str
    version: str
    index: dict[str, Any]
    generator: dict[str, Any]
    strategy: str
    in_flight: int
    max_concurrency: int
