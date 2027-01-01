"""Core domain entities.

All entities are immutable pydantic models that reject unknown fields, so a
typo in serialized data is an error rather than a silently ignored key.
Identifiers are content-derived (see :mod:`ragforge.contracts.ids`), which
makes re-ingesting the same content idempotent.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Metadata values are restricted to JSON scalars so they can be filtered on,
#: stored in SQLite and sent to vector databases without lossy conversion.
MetadataValue = str | int | float | bool
Metadata = dict[str, MetadataValue]


class Model(BaseModel):
    """Base for frozen, strict domain models."""

    model_config = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------------- documents


class SourceSpan(Model):
    """Location of a chunk inside the *normalized* text of its document.

    ``start``/``end`` are character offsets (half-open) into
    :attr:`Document.text`; slicing the document text with them returns exactly
    the chunk text. ``page`` is only set when the loader knows it reliably
    (PDF); offsets into the original binary file are never fabricated.
    """

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    page: int | None = Field(default=None, ge=1)
    heading_path: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _ordered(self) -> SourceSpan:
        if self.end < self.start:
            raise ValueError("span end must not be before start")
        return self


class Document(Model):
    """A loaded, normalized document ready for chunking."""

    document_id: str = Field(min_length=1)
    text: str
    source: str = Field(min_length=1, description="Original path, URL or 'memory:<name>'.")
    title: str | None = None
    media_type: str = "text/plain"
    metadata: Metadata = Field(default_factory=dict)
    #: Character offsets at which a new page starts (PDF only), ascending.
    page_starts: tuple[int, ...] = ()


class DocumentVersion(Model):
    """Identity of one stored revision of a document."""

    document_id: str
    content_hash: str
    source: str
    ingested_at: str = Field(description="UTC timestamp, ISO 8601.")
    chunk_count: int = Field(ge=0)


class Chunk(Model):
    """A contiguous piece of one document version."""

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    document_hash: str
    ordinal: int = Field(ge=0, description="Position of the chunk within its document.")
    text: str
    span: SourceSpan
    token_count: int = Field(ge=0)
    source: str
    title: str | None = None
    #: Identifier of the enclosing section chunk group (parent/child retrieval).
    section_id: str | None = None
    metadata: Metadata = Field(default_factory=dict)


class IngestFailure(Model):
    """One input that could not be ingested, with the reason."""

    source: str
    error_type: str
    message: str


class IngestReport(Model):
    """Outcome of an ingestion batch. Failures are reported, never dropped."""

    added: tuple[str, ...] = ()
    updated: tuple[str, ...] = ()
    unchanged: tuple[str, ...] = ()
    deleted: tuple[str, ...] = ()
    failures: tuple[IngestFailure, ...] = ()
    #: document id -> id of an already stored document with identical content.
    #: Duplicates are still ingested; this is a warning, not a skip.
    duplicate_content: dict[str, str] = Field(default_factory=dict)
    chunks_written: int = 0
    chunks_removed: int = 0
    elapsed_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.failures


# --------------------------------------------------------------------------- retrieval


class ScoreKind(StrEnum):
    """What a retrieval score measures. Scores of different kinds are not comparable."""

    BM25 = "bm25"
    COSINE = "cosine"
    RRF = "rrf"
    RERANK = "rerank"
    LEXICAL = "lexical_overlap"
    GRAPH = "graph"
    MMR = "mmr"


class RetrievalScore(Model):
    """A score plus its meaning; larger is always better within one kind."""

    value: float
    kind: ScoreKind


class RetrievedChunk(Model):
    """A ranked hit. ``rank`` is 1-based within its result list."""

    chunk: Chunk
    score: RetrievalScore
    rank: int = Field(ge=1)
    retriever: str
    #: Rank of this chunk in each contributing list (hybrid fusion provenance).
    component_ranks: dict[str, int] = Field(default_factory=dict)


class RetrievalResult(Model):
    """Ranked hits for one query from one retriever."""

    query: str
    retriever: str
    hits: tuple[RetrievedChunk, ...] = ()
    elapsed_ms: float = 0.0

    @property
    def chunk_ids(self) -> tuple[str, ...]:
        return tuple(hit.chunk.chunk_id for hit in self.hits)

    @property
    def document_ids(self) -> tuple[str, ...]:
        """Unique document ids in rank order (document-level evaluation)."""
        seen: dict[str, None] = {}
        for hit in self.hits:
            seen.setdefault(hit.chunk.document_id, None)
        return tuple(seen)


class GraphExpansion(Model):
    """A chunk reached by graph traversal, with the path that led to it."""

    chunk_id: str
    hops: int = Field(ge=1)
    score: float
    #: Human-readable path, e.g. ("entity:gateway service", "relation:maintained by").
    via: tuple[str, ...] = ()


# --------------------------------------------------------------------------- answers


class Evidence(Model):
    """A chunk selected into the generation context under a stable label."""

    label: str = Field(description="Citation marker shown to the model, e.g. 'E1'.")
    chunk_id: str
    document_id: str
    source: str
    title: str | None = None
    text: str
    span: SourceSpan
    score: RetrievalScore | None = None
    truncated: bool = False


class Citation(Model):
    """A reference from the answer to one evidence item."""

    label: str
    chunk_id: str
    document_id: str
    source: str
    span: SourceSpan
    quote: str | None = Field(default=None, description="Verbatim text from the passage.")
    #: "model": the generator quoted it; "located": RAGForge picked the passage
    #: sentence closest to the answer by lexical overlap (a reading aid).
    quote_origin: str | None = None
    index_version: str = Field(description="Content version of the index the chunk came from.")


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    ABSTAINED = "abstained"
    PARTIAL = "partial"
    ERROR = "error"


class Usage(Model):
    """Resource accounting for one run.

    Token counts come from the provider when it reports them; otherwise they
    are tokenizer estimates and ``tokens_estimated`` is true.
    """

    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_estimated: bool = False
    retrieval_calls: int = 0
    rerank_calls: int = 0
    tool_calls: int = 0
    retrieved_tokens: int = 0


class QualitySignals(Model):
    """Self-reported checks. None means "not measured", never "passed"."""

    citation_integrity: bool | None = None
    citation_issues: tuple[str, ...] = ()
    support_score: float | None = Field(default=None, ge=0.0, le=1.0)
    support_method: str | None = None
    unsupported_sentences: tuple[str, ...] = ()
    retrieval_grade: str | None = None


class TraceEvent(Model):
    """One recorded step of a run. ``data`` holds ids and numbers, not raw text,
    unless the pipeline was configured to record content."""

    seq: int
    kind: str
    name: str
    at_ms: float
    data: dict[str, Any] = Field(default_factory=dict)


class AnswerResult(Model):
    """Final result of ``RAGPipeline.ask``."""

    question: str
    answer: str
    status: AnswerStatus
    reason: str | None = Field(default=None, description="Why the run abstained/was partial.")
    strategy: str
    citations: tuple[Citation, ...] = ()
    evidence: tuple[Evidence, ...] = ()
    quality: QualitySignals = Field(default_factory=QualitySignals)
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
    timings_ms: dict[str, float] = Field(default_factory=dict)
    termination: str = "completed"
    run_id: str = ""
    trace: tuple[TraceEvent, ...] = ()

    @property
    def grounded(self) -> bool:
        """True when the answer is backed by at least one valid citation."""
        return self.status is AnswerStatus.ANSWERED and bool(self.citations)


# --------------------------------------------------------------------------- index identity


class EmbeddingIdentity(Model):
    """Everything that must match for stored vectors to be reusable."""

    name: str
    revision: str | None = None
    dimension: int = Field(gt=0)
    normalized: bool = True
    kind: str = Field(description="'neural' or 'test' (deterministic, non-semantic).")

    @property
    def key(self) -> str:
        return f"{self.name}@{self.revision or 'unpinned'}:{self.dimension}"


class ChunkingIdentity(Model):
    """Chunker name, version, tokenizer and parameters recorded in the manifest."""

    name: str
    version: int
    tokenizer: str
    params: dict[str, MetadataValue] = Field(default_factory=dict)


class IndexCapabilities(Model):
    sparse: bool = True
    dense: bool = True
    graph: bool = False
    metadata_filters: bool = True
    incremental: bool = True


class IndexManifest(Model):
    """Describes a persisted index. Checked on open; a mismatch is a typed error."""

    schema_version: int
    ragforge_version: str
    created_at: str
    updated_at: str
    embedding: EmbeddingIdentity
    chunking: ChunkingIdentity
    document_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    #: Hash over all (chunk_id, document_hash) pairs; changes on every content change.
    content_version: str
    dense_backend: str = "numpy"
    capabilities: IndexCapabilities = Field(default_factory=IndexCapabilities)


class CorpusManifest(Model):
    """Reproducible listing of what an index contains."""

    content_version: str
    documents: tuple[DocumentVersion, ...]
